#include "models/qwen4/ple/upload.h"
#include "models/qwen4/ple/hash.h"
#include "models/qwen4/ple/prepare.h"
#include "models/qwen4/ple/host/table.h"
#include "core/buffer.h"
#include "core/decode_graph.h"
#include "core/transfer.h"
#include "symbol_interpose.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>

namespace {
using namespace ninfer;
using namespace ninfer::models::qwen4::ple;
bool fail_event_record         = false;
std::atomic<bool> fail_decode{false};
std::atomic<bool> block_decode = false;
std::atomic<bool> decoding     = false;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

template <class F>
void rejects(F fn) {
    try {
        fn();
    } catch (const std::logic_error&) { return; }
    throw std::runtime_error("invalid PLE lifecycle operation accepted");
}

template <class F>
void until(F ready) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!ready()) {
        require(std::chrono::steady_clock::now() < end, "PLE completion timed out");
        std::this_thread::yield();
    }
}

template <class T>
T read() {
    T value;
    std::cin.read(reinterpret_cast<char*>(&value), sizeof(value));
    require(bool(std::cin), "truncated test input");
    return value;
}

void emit(const void* data, std::size_t bytes) {
    std::cout.write(static_cast<const char*>(data), bytes);
}

struct Input {
    std::uint32_t tokens = read<std::uint32_t>(), batch = read<std::uint32_t>();
    std::int32_t eos = read<std::int32_t>();
    std::array<std::vector<std::int32_t>, 8> ids;
    std::array<InputRow, 8> rows;
    std::array<std::uint32_t, 8> valid{};

    Input() {
        require(batch && batch <= 8 && tokens && tokens <= 8, "invalid test shape");
        for (std::uint32_t b = 0; b < batch; ++b) {
            valid[b]         = read<std::uint32_t>();
            const auto older = read<std::int32_t>(), previous = read<std::int32_t>();
            ids[b].resize(tokens);
            for (auto& id : ids[b]) id = read<std::int32_t>();
            rows[b] = {{100 + b, 7, 31 + b, {older, previous}}, ids[b]};
        }
    }

    auto inputs() const { return std::span(rows).first(batch); }

    auto lengths() const { return std::span(valid).first(batch); }

    std::size_t bytes() const { return std::size_t(tokens) * batch * 5120; }
};

Ticket prepare(PrepareService& service, const Input& input) {
    std::optional<Ticket> ticket;
    until([&] {
        ticket = service.prepare(input.tokens, input.batch, input.inputs());
        return ticket.has_value();
    });
    return *ticket;
}

void ready(PrepareService& service, Ticket ticket) {
    until([&] {
        const auto s = service.poll(ticket);
        if (s.error) std::rethrow_exception(s.error);
        return s.status == PrepareStatus::HostReady && s.drained;
    });
}

void row_reads(const disk::Table& source) {
    std::array<std::uint16_t, 160 * 8> a, b{};
    a.fill(0xbeef);
    disk::RowReader reader(source, 2, 8, 4, 0);
    reader.begin(0, a, false);
    reader.begin(1, b, true);
    reader.request(0, 0, 44);
    reader.request(0, 1, 44);
    reader.request(1, 0, 44);
    reader.cancel(0, 0, 8);
    until([&] {
        reader.pump();
        return reader.drained(0) && reader.drained(1);
    });
    require(std::all_of(a.begin(), a.end(), [](auto v) { return v == 0xbeef; }),
            "cancelled row reader wrote output");
    require(!reader.error(1), "shared row failed");
    const auto reads = reader.stats().reads;
    reader.release(0);
    reader.request(1, 1, 44);
    require(reader.stats().reads == reads &&
                std::equal(b.begin(), b.begin() + 160, b.begin() + 160),
            "releasing a cancelled owner lost a shared row");
    emit(b.data(), 320);
    reader.release(1);

    disk::RowReader cancellation(source, 2, 8, 1, 0);
    cancellation.begin(0, a, false);
    cancellation.begin(1, b, true);
    cancellation.request(0, 0, 0);
    cancellation.request(1, 0, 46);
    cancellation.cancel(0, 0, 8);
    cancellation.pump();
    require(cancellation.drained(0), "queued cancellation waited for another owner's I/O");
    until([&] {
        cancellation.pump();
        return cancellation.drained(1);
    });
    cancellation.release(0);
    cancellation.release(1);

    disk::RowReader cached(source, 1, 8, 4, 512);
    const auto one = [&] {
        cached.begin(0, b, true);
        cached.request(0, 0, 44);
        until([&] {
            cached.pump();
            return cached.drained(0);
        });
        require(!cached.error(0), "cached row failed");
        cached.release(0);
    };
    one();
    const auto first = cached.stats().reads;
    one();
    require(cached.stats().reads == first, "row cache hit performed I/O");
    cached.begin(0, a, true);
    for (std::uint32_t i = 0; i < 5; ++i) cached.request(0, i, i);
    until([&] {
        cached.pump();
        return cached.drained(0);
    });
    cached.release(0);
    const auto before = cached.stats().reads;
    one();
    require(cached.stats().reads > before, "bounded cache did not evict");
    emit(b.data(), 320);
}

void hashes(const disk::Table& source, const Input& input) {
    // Include INT64_MIN, a unit divisor, exact multiples and the largest representable head.
    HashControls edge{};
    edge.multipliers[0] = INT64_MIN;
    edge.vocab_sizes.fill(1);
    edge.vocab_sizes[0] = std::int64_t{1} << 32;
    edge.vocab_sizes[1] = UINT32_MAX;
    edge.vocab_sizes[2] = 17;
    edge.offsets[3]     = UINT32_MAX;
    std::array<std::uint32_t, kHeads> indices;
    TokenHasher(edge).hash(std::array{1}, {}, input.eos, indices);
    for (std::size_t h = 0; h < kHeads; ++h) {
        const auto remainder = INT64_MIN % edge.vocab_sizes[h];
        const auto expected =
            edge.offsets[h] + (remainder < 0 ? remainder + edge.vocab_sizes[h] : remainder);
        require(indices[h] == expected, "signed reciprocal reduction differs from modulo");
    }
    const TokenHasher hasher(source.parameters().hash);
    for (const auto& row : input.inputs()) {
        std::vector<std::uint32_t> full(input.tokens * 16), split(full.size());
        hasher.hash(row.ids, row.identity.raw_tail, input.eos, full);
        auto tail = row.identity.raw_tail;
        for (std::uint32_t t = 0; t < input.tokens; ++t) {
            hasher.hash(row.ids.subspan(t, 1), tail, input.eos,
                        std::span(split).subspan(t * 16, 16));
            tail = {tail[1], row.ids[t]};
        }
        require(full == split, "chunked hash changed row IDs");
        emit(full.data(), full.size() * sizeof(full[0]));
    }
}

void disk_windows(const disk::Table& source, const Input& input, bool failure) {
    HostBuffer first(input.bytes()), second(input.bytes());
    const std::array outputs{first.span(), second.span()};
    PrepareService service(source, input.eos,
                           {.max_positions = input.tokens * input.batch,
                            .max_rows      = input.batch,
                            .io_depth      = 4,
                            .cache_bytes   = 512},
                           outputs);
    if (!failure) {
        const std::array empty{InputRow{input.rows[0].identity, {}}};
        const auto cancelled = service.prepare(1, empty.size(), empty);
        require(cancelled.has_value(), "initial window admission failed");
        service.cancel(*cancelled);
        require(!service.prepare(1, empty.size(), empty, false),
                "prefetch consumed the last required slot");
        rejects([&] { service.prioritize(*cancelled); });
        until([&] { return service.poll(*cancelled).drained; });
        service.release(*cancelled);
    }
    const auto full = prepare(service, input);
    if (failure) {
        service.seal(full, input.lengths());
        until([&] {
            const auto s = service.poll(full);
            return s.status == PrepareStatus::Failed && s.drained;
        });
        require(bool(service.poll(full).error), "failed window lost its error");
        rejects([&] { (void)service.embedding(full); });
        service.release(full);
        return;
    }
    auto incremental = input.rows;
    for (std::uint32_t b = 0; b < input.batch; ++b)
        incremental[b].ids = incremental[b].ids.first(1);
    std::optional<Ticket> next;
    until([&] {
        next = service.prepare(input.tokens, input.batch, std::span(incremental).first(input.batch),
                               false);
        return next.has_value();
    });
    require(!service.prepare(input.tokens, input.batch, input.inputs()),
            "unbounded PLE window admission");
    rejects([&] { service.release(full); });
    rejects([&] { (void)service.embedding(full); });
    service.prioritize(*next);
    for (std::uint32_t t = 1; t < input.tokens; ++t) {
        std::array<Append, 8> append;
        for (std::uint32_t b = 0; b < input.batch; ++b)
            append[b] = {b, input.rows[b].ids.subspan(t, 1)};
        service.append(*next, std::span(append).first(input.batch));
    }
    require(service.poll(*next).status == PrepareStatus::Preparing, "unsealed window published E");
    service.seal(full, input.lengths());
    service.seal(*next, input.lengths());
    rejects([&] { service.append(*next, {}); });
    ready(service, full);
    ready(service, *next);
    for (auto ticket : {full, *next}) {
        const auto e = service.embedding(ticket);
        require(e.window.tokens == input.tokens && e.window.batch == input.batch &&
                    e.window.identities[0].sequence == 100 && e.window.identities[0].frontier == 31,
                "window identity/shape changed");
        emit(e.values.data, e.values.bytes);
    }
    service.release(full);
    rejects([&] { (void)service.poll(full); });
    const auto cancelled = prepare(service, input);
    require(cancelled.slot == full.slot && cancelled.generation != full.generation,
            "slot reused without a new generation");
    service.cancel(cancelled);
    until([&] {
        const auto s = service.poll(cancelled);
        return s.status == PrepareStatus::Cancelled && s.drained;
    });
    service.cancel(cancelled);
    require(service.poll(cancelled).drained, "repeated cancel restarted retirement");
    service.release(cancelled);
    service.release(*next);

    const auto reads = service.stats().reads;
    const std::array empty{InputRow{input.rows[0].identity, {}}};
    std::optional<Ticket> zero;
    until([&] {
        zero = service.prepare(1, empty.size(), empty);
        return zero.has_value();
    });
    service.seal(*zero, std::array<std::uint32_t, 1>{0});
    ready(service, *zero);
    const auto embedding = service.embedding(*zero);
    const auto* words    = static_cast<const std::uint16_t*>(embedding.values.data);
    require(embedding.values.bytes == 5120 &&
                std::all_of(words, words + 2560, [](auto w) { return w == 0; }),
            "empty reshaped window retained old E");
    require(service.stats().reads == reads, "empty window read the table");
    service.release(*zero);
}

void resident_windows(const host::Table& table, const disk::Table& disk, const Input& input) {
    const auto row                   = table.row_geometry();
    constexpr std::uint32_t capacity = 320;
    const PrepareOptions options{
        .max_positions = capacity, .max_rows = input.batch, .io_depth = 8, .cache_bytes = 4096};
    HostBuffer first(capacity * row.embedding_bytes()), second(capacity * row.embedding_bytes());
    HostBuffer reference(capacity * row.embedding_bytes());
    const std::array outputs{first.span(), second.span()};
    const std::array disk_outputs{reference.span()};
    PrepareService memory(table, input.eos, options, outputs);
    PrepareService storage(disk, input.eos, options, disk_outputs);
    require(memory.memory_bytes() == PrepareService::host_memory_bytes(options, outputs.size()),
            "PLE Host preparation memory estimate diverged");

    // A short verify window begins with a known prefix and appends candidates before sealing.
    const auto& identity = input.rows[0].identity;
    const auto ids       = std::span(input.ids[0]);
    const std::array initial{InputRow{identity, ids.first(1)}};
    const std::array complete{InputRow{identity, ids}};
    const auto verify      = memory.prepare(input.tokens, 2, initial).value();
    const auto disk_verify = storage.prepare(input.tokens, 2, complete).value();
    require(memory.poll(verify).drained, "small PLE preparation did not complete inline");
    rejects([&] { memory.release(verify); });
    memory.append(verify, std::array{Append{0, ids.subspan(1)}});
    const std::array<std::uint32_t, 1> valid{input.tokens - 2};
    memory.seal(verify, valid);
    storage.seal(disk_verify, valid);
    require(memory.poll(verify).status == PrepareStatus::HostReady,
            "small PLE seal did not publish inline");
    ready(storage, disk_verify);
    auto compare = [&](Ticket actual, Ticket expected) {
        const auto a = memory.embedding(actual);
        const auto e = storage.embedding(expected);
        require(a.values.bytes == e.values.bytes &&
                    std::memcmp(a.values.data, e.values.data, a.values.bytes) == 0,
                "Host/Disk prepared embeddings differ");
        require(a.values.data == outputs[actual.slot].data &&
                    std::ranges::equal(a.window.valid_columns, e.window.valid_columns) &&
                    std::ranges::equal(a.window.segment_offsets, e.window.segment_offsets),
                "PLE prepared view disagrees with the window or output");
    };
    compare(verify, disk_verify);
    memory.release(verify);
    storage.release(disk_verify);
    rejects([&] { (void)memory.poll(verify); });

    // Unequal packed segments cross multiple hash/decode chunks and the Host pool threshold.
    std::vector<std::int32_t> prefill(273);
    for (std::size_t i = 0; i < prefill.size(); ++i)
        prefill[i] = i % 17 ? INT32_MAX - 31 * i : input.eos;
    const auto sequence = std::span(prefill);
    const std::array segments{InputRow{input.rows[0].identity, sequence.first(1)},
                              InputRow{input.rows[1].identity, sequence.subspan(1, 143)},
                              InputRow{input.rows[2].identity, sequence.subspan(144)}};
    auto large = memory.prepare_ragged(prefill.size(), segments).value();
    std::optional<Ticket> disk_large;
    until([&] {
        disk_large = storage.prepare_ragged(prefill.size(), segments);
        return disk_large.has_value();
    });
    ready(memory, large);
    ready(storage, *disk_large);
    compare(large, *disk_large);
    memory.release(large);
    storage.release(*disk_large);

    // Seal while work may still be in flight. The inactive suffix must stay zero once ready.
    const std::array dense{InputRow{identity, sequence}};
    large = memory.prepare(prefill.size(), 1, dense).value();
    memory.seal(large, std::array<std::uint32_t, 1>{2});
    ready(memory, large);
    const auto embedding = memory.embedding(large);
    const auto words     = std::span(static_cast<const std::uint16_t*>(embedding.values.data),
                                     embedding.values.bytes / 2);
    require(std::ranges::all_of(words.subspan(2 * row.embedding_elements()),
                                [](auto word) { return word == 0; }),
            "Host worker wrote to the sealed suffix");
    memory.release(large);

    large = memory.prepare_ragged(prefill.size(), segments).value();
    memory.cancel(large);
    until([&] {
        const auto state = memory.poll(large);
        return state.status == PrepareStatus::Cancelled && state.drained;
    });
    rejects([&] { (void)memory.embedding(large); });
    memory.release(large);
    const auto reused = memory.prepare_ragged(prefill.size(), segments).value();
    require(reused.slot == large.slot && reused.generation > large.generation,
            "cancelled Host slot was not safely reused");
    ready(memory, reused);
    memory.release(reused);
    require(memory.stats().rows > 0 && memory.stats().reads == 0 && memory.stats().read_bytes == 0,
            "resident preparation reported disk I/O");
}

void resident_worker_lifecycle(const host::Table& table) {
    constexpr int tokens = 256;
    HostBuffer buffer(tokens * table.row_geometry().embedding_bytes());
    const std::array outputs{buffer.span()};
    PrepareService service(table, 7, {.max_positions = tokens, .max_rows = 1}, outputs);
    const std::vector<std::int32_t> ids(tokens, 1);
    const std::array input{InputRow{{1, 7, 0, {1, 2}}, ids}};
    const std::array single{InputRow{input.front().identity, std::span(ids).first(1)}};
    fail_decode               = true;
    const auto inline_ticket  = service.prepare_ragged(1, single).value();
    const auto inline_failure = service.poll(inline_ticket);
    require(inline_failure.status == PrepareStatus::Failed && inline_failure.drained &&
                bool(inline_failure.error),
            "inline failure was not immediately drained");
    service.release(inline_ticket);

    const auto ticket = service.prepare_ragged(tokens, input).value();
    until([&] {
        const auto state = service.poll(ticket);
        require(state.status != PrepareStatus::HostReady,
                "Host preparation published a corrupt pooled result");
        if (state.status != PrepareStatus::Failed) return false;
        require(state.drained && bool(state.error), "first pooled failure was not drained");
        return true;
    });
    service.release(ticket);

    fail_decode = false;
    const CpuTopology topology;
    if (cpu_worker_order(topology.info()).size() < 2) return;

    struct Unblock {
        ~Unblock() {
            block_decode.store(false, std::memory_order_release);
            block_decode.notify_all();
        }
    };

    block_decode.store(true, std::memory_order_release);
    {
        Unblock unblock;
        const auto cancelled = service.prepare_ragged(tokens, input).value();
        until([] { return decoding.load(std::memory_order_acquire); });
        service.cancel(cancelled);
        const auto in_flight = service.poll(cancelled);
        require(in_flight.status == PrepareStatus::Cancelled && !in_flight.drained,
                "cancelled test window did not have a live writer");
        rejects([&] { service.release(cancelled); });
        block_decode.store(false, std::memory_order_release);
        block_decode.notify_all();
        until([&] {
            const auto state = service.poll(cancelled);
            require(state.status == PrepareStatus::Cancelled && !state.error,
                    "a cancelled window published a worker error");
            return state.drained;
        });
        service.release(cancelled);
    }
}

void padded_host(const disk::Table& source, const Input& input) {
    constexpr std::uint32_t capacity = 17, logical_rows = 9, physical_rows = 10;
    HostBuffer output(std::size_t(input.tokens) * capacity * RowGeometry{160}.embedding_bytes());
    const std::array outputs{output.span()};
    const PrepareOptions options{.max_positions = input.tokens * capacity,
                                 .max_rows      = capacity,
                                 .io_depth      = 4,
                                 .cache_bytes   = 512};
    PrepareService service(source, input.eos, options, outputs);
    require(service.memory_bytes() == PrepareService::memory_bytes(source.geometry(), options, 1),
            "PLE metadata capacity is missing from its resource plan");
    std::vector<InputRow> rows(logical_rows, input.rows[0]);
    for (std::uint32_t row = 0; row < logical_rows; ++row) rows[row].identity.sequence += row;
    std::optional<Ticket> ticket;
    until([&] {
        ticket = service.prepare(input.tokens, physical_rows, rows);
        return ticket.has_value();
    });
    service.seal(*ticket, std::vector<std::uint32_t>(logical_rows, input.tokens));
    ready(service, *ticket);
    const auto view = service.embedding(*ticket);
    require(
        view.window.batch == physical_rows && view.window.valid_columns.size() == physical_rows &&
            view.window.identities.size() == logical_rows && view.window.valid_columns.back() == 0,
        "PLE padding invented a logical identity or active row");
    const auto row_words = std::size_t(input.tokens) * RowGeometry{160}.embedding_elements();
    const auto* words    = static_cast<const std::uint16_t*>(view.values.data);
    for (std::uint32_t row = 1; row < logical_rows; ++row)
        require(std::equal(words, words + row_words, words + row * row_words),
                "PLE enlarged logical batch changed embedding values");
    require(std::all_of(words + logical_rows * row_words, words + physical_rows * row_words,
                        [](auto value) { return value == 0; }),
            "PLE padding contains nonzero embeddings");
    service.release(*ticket);
    until([&] {
        rows[0].ids = rows[0].ids.first(1);
        ticket      = service.prepare(1, 12, std::span(rows).first(1));
        return ticket.has_value();
    });
    service.seal(*ticket, std::array<std::uint32_t, 1>{1});
    ready(service, *ticket);
    const auto reshaped = service.embedding(*ticket);
    require(reshaped.window.identities.size() == 1 && reshaped.window.valid_columns.size() == 12,
            "PLE reshaped window retained old identities");
    const auto* padded = static_cast<const std::uint16_t*>(reshaped.values.data);
    require(std::all_of(padded + RowGeometry{160}.embedding_elements(),
                        padded + 12 * RowGeometry{160}.embedding_elements(),
                        [](auto value) { return value == 0; }),
            "PLE reused padding retained previous embeddings");
    service.release(*ticket);
}

constexpr std::uint32_t ragged_tokens = 8;

Ticket prepare_ragged(PrepareService& service, const Input& input) {
    const std::array rows{input.rows[0],
                          InputRow{input.rows[1].identity, input.rows[1].ids.first(2)},
                          InputRow{input.rows[3].identity, input.rows[3].ids.first(1)}};
    rejects([&] { (void)service.prepare_ragged(ragged_tokens - 1, rows); });
    std::optional<Ticket> ticket;
    until([&] {
        ticket = service.prepare_ragged(ragged_tokens, rows);
        return ticket.has_value();
    });
    rejects([&] { service.append(*ticket, {}); });
    ready(service, *ticket);
    const auto embedding = service.embedding(*ticket);
    const auto& window   = embedding.window;
    require(window.tokens == ragged_tokens && window.batch == 1 &&
                std::ranges::equal(window.valid_columns, std::array{ragged_tokens}) &&
                std::ranges::equal(window.segment_offsets, std::array{0U, 5U, 7U}) &&
                window.identities.size() == rows.size() &&
                embedding.values.bytes == ragged_tokens * RowGeometry{160}.embedding_bytes(),
            "ragged PLE changed its physical slab or segment boundaries");
    for (std::size_t s = 0; s < rows.size(); ++s)
        require(window.identities[s].sequence == rows[s].identity.sequence &&
                    window.identities[s].raw_tail == rows[s].identity.raw_tail,
                "ragged PLE changed a segment identity");
    return *ticket;
}

void ragged_host(const disk::Table& source, const Input& input) {
    HostBuffer output(ragged_tokens * RowGeometry{160}.embedding_bytes());
    const std::array outputs{output.span()};
    PrepareService service(source, input.eos,
                           {.max_positions = ragged_tokens, .max_rows = 3, .io_depth = 4}, outputs);
    // The same lengths would require 5 * 3 physical positions in a rectangular window.
    const auto ticket    = prepare_ragged(service, input);
    const auto embedding = service.embedding(ticket);
    emit(embedding.values.data, embedding.values.bytes);
    service.release(ticket);
}

class StreamGate {
public:
    explicit StreamGate(cudaStream_t stream) : stream_(stream) {
        CUDA_CHECK(cudaLaunchHostFunc(
            stream,
            [](void* argument) {
                auto& gate = *static_cast<StreamGate*>(argument);
                while (!gate.open_.load(std::memory_order_acquire)) std::this_thread::yield();
            },
            this));
    }

    ~StreamGate() {
        open();
        (void)cudaStreamSynchronize(stream_);
    }

    void open() { open_.store(true, std::memory_order_release); }
private:
    cudaStream_t stream_;
    std::atomic<bool> open_{false};
};

void gpu(const disk::Table& source, const Input& input) {
    DeviceContext context;
    UploadSlots uploads(context, input.tokens * input.batch, 2, source.parameters().row);
    PrepareService service(source, input.eos,
                           {.max_positions = input.tokens * input.batch,
                            .max_rows      = input.batch,
                            .io_depth      = 4,
                            .cache_bytes   = 512},
                           uploads.host_slots());
    const auto try_release = [&](Ticket ticket) {
        const auto state = service.poll(ticket);
        if (state.status == PrepareStatus::Preparing || !state.drained ||
            !uploads.try_release(ticket)) {
            return false;
        }
        service.release(ticket);
        return true;
    };
    DeviceBuffer copied(context.device(), input.bytes());
    std::vector<std::uint16_t> actual(input.bytes() / 2);
    const auto ticket = prepare(service, input);
    service.seal(ticket, input.lengths());
    ready(service, ticket);
    {
        StreamGate transfer(context.transfer_stream()), consumer(context.stream());
        uploads.upload(service.embedding(ticket), context.transfer_view());
        const auto binding = uploads.acquire(ticket, context.execution_view());
        binding.ready.wait(context.stream());
        const auto& e = binding.values;
        copy_bytes_async(copied.span(), {e.data, e.bytes(), e.device}, context.execution_view());
        binding.consumed.record(context.stream());
        uploads.consumer_submitted(ticket, context.execution_view());
        service.cancel(ticket);
        until([&] {
            const auto s = service.poll(ticket);
            return s.status == PrepareStatus::Cancelled && s.drained;
        });
        require(!try_release(ticket), "pending H2D released its pinned source");
        rejects([&] { (void)service.embedding(ticket); });
        transfer.open();
        until([&] { return uploads.upload_complete(ticket); });
        require(!try_release(ticket), "pending consumer released Device E");
        consumer.open();
        until([&] { return try_release(ticket); });
    }
    copied.copy_to_host(actual.data(), input.bytes());
    emit(actual.data(), input.bytes());

    for (bool consumer_failure : {false, true}) {
        const auto failed = prepare(service, input);
        service.seal(failed, input.lengths());
        ready(service, failed);
        bool rejected = false;
        try {
            fail_event_record = !consumer_failure;
            uploads.upload(service.embedding(failed), context.transfer_view());
            const auto binding = uploads.acquire(failed, context.execution_view());
            binding.ready.wait(context.stream());
            const auto& e = binding.values;
            copy_bytes_async(copied.span(), {e.data, e.bytes(), e.device},
                             context.execution_view());
            fail_event_record = true;
            binding.consumed.record(context.stream());
            uploads.consumer_submitted(failed, context.execution_view());
        } catch (const std::runtime_error&) {
            rejected = true;
            if (consumer_failure) {
                require(!uploads.try_release(failed), "failed record released a live consumer");
                // The submitter owns the failed consumer submission. Establish completion
                // before returning the slot, just as Program cancellation does.
                auto binding = uploads.binding(failed.slot, input.tokens, input.batch);
                binding.consumed.record(context.stream());
                uploads.consumer_submitted(failed, context.execution_view());
            }
            service.cancel(failed);
        }
        require(rejected && !fail_event_record, "CUDA event failure was not reported");
        until([&] { return try_release(failed); });
    }

    const auto again = prepare(service, input);
    service.seal(again, input.lengths());
    const auto captured = uploads.binding(again.slot, input.tokens, input.batch);
    const auto& fixed   = captured.values;
    DecodeGraphDefinition child, definition;
    child.capture(context.stream(), [&] {
        captured.ready.wait_external(context.stream());
        copy_bytes_async(copied.span(), {fixed.data, fixed.bytes(), fixed.device},
                         context.execution_view());
        captured.consumed.record_external(context.stream());
    });
    definition.capture(context.stream(), [&] { (void)child.append_to(context.stream()); });
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    ready(service, again);
    uploads.upload(service.embedding(again), context.transfer_view());
    const auto binding = uploads.acquire(again, context.execution_view());
    const auto& e      = binding.values;
    require(e.data == fixed.data, "Device E changed its captured address");
    {
        StreamGate gate(context.stream());
        graph.launch(context.stream());
        uploads.consumer_submitted(again, context.execution_view());
        until([&] { return uploads.upload_complete(again); });
        require(!try_release(again), "child event retained the previous completed generation");
        gate.open();
    }
    until([&] { return try_release(again); });
    copied.copy_to_host(actual.data(), input.bytes());
    emit(actual.data(), input.bytes());

    const auto ragged = prepare_ragged(service, input);
    uploads.upload(service.embedding(ragged), context.transfer_view());
    const auto packed = uploads.acquire(ragged, context.execution_view());
    packed.ready.wait(context.stream());
    const auto& values = packed.values;
    require(values.ne[1] == ragged_tokens && values.ne[2] == 1, "packed upload padded its slab");
    copy_bytes_async(copied.span().subspan(0, values.bytes()),
                     {values.data, values.bytes(), values.device}, context.execution_view());
    packed.consumed.record(context.stream());
    uploads.consumer_submitted(ragged, context.execution_view());
    until([&] { return try_release(ragged); });
    copied.copy_to_host(actual.data(), values.bytes());
    emit(actual.data(), values.bytes());
}
} // namespace

// Hold a Host row worker inside the codec until the test cancels its ticket.
void ninfer::decode_nf4_row_validated(std::span<const std::byte> encoded, const Nf4Bf16Lut& lut,
                                      std::span<std::uint16_t> output) {
    static const auto real = ninfer::test::next_symbol<decltype(&ninfer::decode_nf4_row_validated)>(
        "_ZN6ninfer24decode_nf4_row_validatedESt4spanIKSt4byteLm18446744073709551615EERKNS_"
        "10Nf4Bf16LutES0_"
        "ItLm18446744073709551615EE");
    if (block_decode.load(std::memory_order_acquire)) {
        decoding.store(true, std::memory_order_release);
        block_decode.wait(true, std::memory_order_acquire);
    }
    if (fail_decode.load()) throw std::runtime_error("injected decode failure");
    real(encoded, lut, output);
}

extern "C" cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    static const auto real =
        ninfer::test::next_symbol<cudaError_t (*)(cudaEvent_t, cudaStream_t)>("cudaEventRecord");
    if (fail_event_record) {
        fail_event_record = false;
        return cudaErrorInvalidResourceHandle;
    }
    return real(event, stream);
}

int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("expected ARTIFACT --host|--gpu|--failure|--resident");
        const std::string_view mode = argv[2];
        if (mode == "--gpu") {
            int count         = 0;
            const auto status = cudaGetDeviceCount(&count);
            if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
                (status == cudaSuccess && !count))
                return 77;
            CUDA_CHECK(status);
        }
        Input input;
        artifact::Reader resident_reader(argv[1]);
        auto load = [&](const artifact::Reader& reader) {
            return load_lookup_parameters(
                reader, reader.directory().bindings.at("text/layers/1/ple/table"),
                reader.read_object(
                    reader.directory().component("text").resources.at("ple_hash_controls")),
                {3, 8});
        };
        auto params = load(resident_reader);
        if (mode == "--resident-failure") {
            try {
                const host::Table resident(resident_reader, params);
            } catch (const artifact::ArtifactError& error) {
                require(std::string_view(error.what()).find("invalid NF4 scale word") !=
                            std::string_view::npos,
                        "wrong error for corrupt resident scale");
                return 0;
            }
            throw std::runtime_error("resident loader accepted corrupt NF4 scale");
        }
        disk::Table source(resident_reader, params);
        if (mode == "--resident") {
            const host::Table resident(resident_reader, params);
            resident_windows(resident, source, input);
            resident_worker_lifecycle(resident);
        } else if (mode == "--failure")
            disk_windows(source, input, true);
        else if (mode == "--host") {
            row_reads(source);
            hashes(source, input);
            disk_windows(source, input, false);
            padded_host(source, input);
            ragged_host(source, input);
        } else if (mode == "--gpu")
            gpu(source, input);
        else
            throw std::invalid_argument("unknown test mode");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
