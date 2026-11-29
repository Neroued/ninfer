#include "core/buffer.h"
#include "core/decode_graph.h"
#include "distributed/communication/preparation.h"
#include "models/common/context/transfer.h"
#include "models/common/context/wire.h"
#include "ninfer/ops/collective.h"
#include "product/config/options.h"
#include "runtime/executor/distributed_executor.h"
#include "runtime/executor/worker_loop.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <bit>
#include <limits>
#include <sys/wait.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <thread>

namespace {
using namespace ninfer;
namespace dist = ninfer::distributed;
namespace wire = dist::wire;
namespace rt   = ninfer::runtime;
namespace ctx  = ninfer::models::context;

constexpr std::size_t kContextBytes   = 16384;
constexpr std::size_t kPeerChunkBytes = 512;
constexpr std::array<std::uint32_t, 2> kPeerMembers{0, 1};

enum class Operation : std::uint8_t {
    Sum,
    Words,
    Maximum,
    Gather,
    Scatter,
    Broadcast,
    Exchange,
    State,
    ContextCopy,
    ContextScatter
};

bool peer_operation(Operation operation) {
    return operation == Operation::ContextCopy || operation == Operation::ContextScatter;
}

bool context_operation(Operation operation) {
    return operation == Operation::State || peer_operation(operation);
}

std::vector<ctx::ContextRange> peer_ranges(Operation operation, bool source, std::size_t bytes) {
    using Memory = ctx::ContextMemory;
    if (operation == Operation::ContextCopy) return {{Memory::Device, source ? 0 : 8192, bytes}};
    if (source)
        return {{Memory::Device, 64, 111},
                {Memory::Device, 512, 602},
                {Memory::Device, 2048, bytes - 713}};
    return {{Memory::Device, 8192, 317}, {Memory::Device, 9200, bytes - 317}};
}

ctx::ContextActions peer_actions(Operation operation, std::size_t bytes, dist::RankId rank) {
    ctx::ContextActions actions;
    for (const auto sender : kPeerMembers) {
        const bool send = sender == rank;
        actions.operations.emplace_back(
            ctx::PeerCopy{1 - rank, send, peer_ranges(operation, send, bytes), {}, 1, 0});
    }
    return actions;
}

std::uint8_t context_byte(std::size_t offset, dist::RankId rank) {
    return static_cast<std::uint8_t>((offset * 37 + rank * 91 + 13) % 251);
}

struct Work {
    Operation operation = Operation::Sum;
    DType dtype         = DType::FP32;
    std::uint32_t count = 257;
    bool graph = false, decision = false, delay = false;
    std::int32_t fail_rank = -1;
    std::int32_t only_rank = -1;
    bool await_cancel      = false;
    ctx::ContextActions actions;
};

struct Result {
    std::uint64_t state = 0;
};

struct Commit {
    std::uint32_t accepted = 1;
};

struct Types {
    using Work   = ::Work;
    using Result = ::Result;
    using Commit = ::Commit;

    static ExecutionWork describe_work(const Work& work) {
        return {ExecutionKind::Decode, 1, work.count, work.count};
    }
};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Codec {
    rt::protocol::ControlBudget control_budget() const noexcept {
        return {4096, 4096, 4096, 1024, 4096, 65536};
    }

    void validate_work(const Work& w, rt::FrameKind kind) const {
        require(w.count && w.count <= 4096, "fixture extent is invalid");
        require(context_operation(w.operation) == (kind == rt::FrameKind::Context),
                "fixture frame kind differs");
        require(w.operation != Operation::ContextScatter || w.count > 713,
                "scattered fixture payload is too small");
    }

    rt::protocol::Scope scope(const Work& work, const dist::ExecutionTopology& topology) const {
        if (work.only_rank >= 0) {
            require(work.operation == Operation::State, "partial-owner work must be local");
            const auto owner = static_cast<dist::RankId>(work.only_rank);
            return {{owner}, owner};
        }
        rt::protocol::Scope out{{}, topology.output_rank};
        for (const auto& rank : topology.ranks) out.owners.push_back(rank.rank);
        return out;
    }

    void encode_work(wire::Encoder& out, const Work& w, dist::RankId rank) const {
        out.u8(static_cast<std::uint8_t>(w.operation));
        out.u8(static_cast<std::uint8_t>(w.dtype));
        out.u32(w.count);
        out.boolean(w.graph);
        out.boolean(w.decision);
        out.boolean(w.delay);
        out.i32(w.fail_rank);
        out.i32(w.only_rank);
        out.boolean(w.await_cancel);
        if (peer_operation(w.operation))
            ctx::encode_actions(out, peer_actions(w.operation, w.count, rank));
    }

    Work decode_work(wire::Decoder& in) const {
        Work work{static_cast<Operation>(in.u8()),
                  static_cast<DType>(in.u8()),
                  in.u32(),
                  in.boolean(),
                  in.boolean(),
                  in.boolean(),
                  in.i32(),
                  in.i32(),
                  in.boolean()};
        if (peer_operation(work.operation)) work.actions = ctx::decode_actions(in);
        return work;
    }

    void encode_result(wire::Encoder& out, const Result& r) const { out.u64(r.state); }

    Result decode_result(wire::Decoder& in) const { return {in.u64()}; }

    void encode_commit(wire::Encoder& out, const Commit& c, dist::RankId) const {
        out.u32(c.accepted);
    }

    Commit decode_commit(wire::Decoder& in) const { return {in.u32()}; }

    void validate_decision(const Work&, const rt::DecisionRequest& request,
                           const rt::DecisionInput& input) const {
        require(input.stage == request.stage && input.rows.size() == 1 &&
                    input.rows[0].words.size() == 1,
                "fixture decision is invalid");
    }

    void validate_commit(const Work&, const Result&, const Commit& c) const {
        require(c.accepted == 1, "invalid fixture commit");
    }

    Result merge_context_results(const rt::protocol::Scope& scope,
                                 const std::vector<std::optional<Result>>& results) const {
        const auto expected = results.at(scope.result_owner).value();
        for (auto rank : scope.owners)
            require(results.at(rank)->state == expected.state, "rank states disagree");
        return expected;
    }

    void bind_input_storage(MemorySpan) {}

    std::optional<std::uint64_t> receive_input(wire::Kind, std::span<const std::byte>) {
        throw std::logic_error("execution codec has no input resources");
    }
};

class Program {
public:
    explicit Program(dist::WorkerConnection& connection)
        : connection_(connection), device_(connection.device()),
          group_(connection.communication().group(0)), compute_(device_, 131072),
          context_(device_, kContextBytes), state_(device_.device(), sizeof(std::uint64_t)),
          context_stream_(device_), peer_staging_(device_.device(), kPeerChunkBytes),
          storage_(context_.source.span(), {}, {}, group_.rank()),
          migration_(device_, storage_, device_.execution_view(context_stream_.stream()), 0, 4,
                     {&connection.communication().group(1), kPeerMembers, peer_staging_.span(),
                      kPeerChunkBytes}) {
        state_.fill();
    }

    ~Program() {
        try {
            drain();
        } catch (...) {}
    }

    rt::ExecutionCapacity capacity() const noexcept { return {1, 1}; }

    void validate_work(const Work& w, rt::FrameKind kind) const { Codec{}.validate_work(w, kind); }

    void start(rt::ExecutionRequest<Types>&& request) {
        auto& f = frame(request.ticket.frame);
        require(f.phase == Phase::Empty, "fixture frame is still occupied");
        f.request     = std::move(request);
        f.command     = f.request.command;
        f.phase       = Phase::Running;
        f.cancelled   = false;
        const auto& w = f.request.work;
        if (w.fail_rank == static_cast<std::int32_t>(group_.rank()))
            throw std::runtime_error("injected rank execution failure");
        f.ready_at = std::chrono::steady_clock::now() +
                     std::chrono::milliseconds(w.delay && group_.rank() == 1 ? 60 : 0);
        if (peer_operation(w.operation)) {
            start_peer(f);
            return;
        }
        if (w.operation == Operation::State) {
            CUDA_CHECK(cudaMemcpyAsync(f.output.data(), state_.data(), sizeof(std::uint64_t),
                                       cudaMemcpyDeviceToHost, device_.stream()));
        } else {
            fill(f);
            CUDA_CHECK(cudaMemcpyAsync(f.source.data(), f.input.data(), f.input_bytes,
                                       cudaMemcpyHostToDevice, device_.stream()));
            if (w.graph) {
                group_.record_graph(f.communication, [&] {
                    const auto before = group_.captured_work();
                    f.definition.capture(device_.stream(), [&] { collective(f); });
                    const auto after    = group_.captured_work();
                    std::uint64_t calls = 0, bytes = 0;
                    for (std::size_t i = 0; i < after.size(); ++i) {
                        require(before.at(i).backend == after[i].backend,
                                "capture snapshot backend");
                        for (std::size_t op = 0; op < after[i].work.calls.size(); ++op) {
                            calls += after[i].work.calls[op] - before[i].work.calls[op];
                            bytes +=
                                after[i].work.payload_bytes[op] - before[i].work.payload_bytes[op];
                        }
                    }
                    require(calls == (w.operation == Operation::Exchange ? 2U : 1U) && bytes > 0,
                            "captured collective work delta");
                });
                f.graph.instantiate(f.definition);
                for (int i = 0; i < 4; ++i) {
                    f.graph.launch(device_.stream());
                    group_.replayed(f.communication);
                }
            } else
                collective(f);
            CUDA_CHECK(cudaMemcpyAsync(f.output.data(), f.destination.data(), f.output_bytes,
                                       cudaMemcpyDeviceToHost, device_.stream()));
        }
        f.done.record(device_.stream());
    }

    void validate_decision(rt::ExecutionTicket ticket, const rt::DecisionInput& input) const {
        require(compute_.request.ticket == ticket && compute_.phase == Phase::Decision &&
                    input.stage == 0,
                "fixture decision arrived before its stage");
    }

    void supply(rt::ExecutionTicket ticket, rt::CommandSequence command,
                rt::DecisionInput&& input) {
        auto& f   = find(ticket);
        f.command = command;
        events_.emplace_back(
            rt::DecisionConsumed{ticket, input.stage, {{0, input.rows[0].words.size() * 4}}});
        // A second collective makes a missed or skipped decision stage observable.
        collective(f);
        f.done.record(device_.stream());
        f.phase = Phase::AfterDecision;
    }

    void prepare_commit(rt::ExecutionTicket ticket, Commit&) const {
        require(compute_.request.ticket == ticket && compute_.phase == Phase::Result,
                "fixture commit arrived before local result");
    }

    void commit(rt::ExecutionTicket ticket, rt::CommandSequence command, Commit&& value) {
        auto& f = find(ticket);
        state_value_ += value.accepted;
        std::memcpy(f.input.data(), &state_value_, sizeof(state_value_));
        CUDA_CHECK(cudaMemcpyAsync(state_.data(), f.input.data(), sizeof(state_value_),
                                   cudaMemcpyHostToDevice, device_.stream()));
        f.command = command;
        f.done.record(device_.stream());
        f.phase = Phase::Retiring;
    }

    bool can_discard(rt::ExecutionTicket ticket) const {
        if (ticket.frame.kind == rt::FrameKind::Context)
            return context_.request.ticket == ticket && context_.phase == Phase::Running;
        return compute_.request.ticket == ticket &&
               (compute_.phase == Phase::Decision || compute_.phase == Phase::Result);
    }

    void discard(rt::ExecutionTicket ticket, rt::CommandSequence command) {
        auto& f = find(ticket);
        require(can_discard(ticket), "fixture cancelled an unfinished communication stage");
        f.command = command;
        if (ticket.frame.kind == rt::FrameKind::Context) {
            f.cancelled = true;
            return;
        }
        f.done.record(device_.stream());
        f.phase = Phase::Retiring;
    }

    std::optional<rt::ExecutionEvent<Types>> poll() {
        for (auto* f : {&compute_, &context_}) {
            if (f->phase == Phase::Empty || f->phase == Phase::Decision ||
                f->phase == Phase::Result || !f->done.ready() ||
                (f->request.work.await_cancel && !f->cancelled) ||
                std::chrono::steady_clock::now() < f->ready_at)
                continue;
            if (f->phase == Phase::Retiring) {
                events_.emplace_back(rt::DeviceRetired{f->request.ticket, f->command});
                f->graph.reset();
                f->definition.reset();
                f->phase = Phase::Empty;
                continue;
            }
            if (peer_operation(f->request.work.operation)) {
                verify_peer(*f);
                migration_.finish();
            } else if (f->request.work.operation != Operation::State)
                verify(*f);
            if (f->cancelled) {
                f->phase = Phase::Retiring;
                continue;
            }
            if (f->phase == Phase::Running && f->request.work.decision) {
                f->phase = Phase::Decision;
                events_.emplace_back(rt::DecisionNeeded{f->request.ticket, {0, 32, {{0, {}}}}});
                continue;
            }
            std::uint64_t state = state_value_;
            if (f->request.work.operation == Operation::State)
                std::memcpy(&state, f->output.data(), sizeof(state));
            events_.emplace_back(rt::ResultReady<Types>{f->request.ticket, {state}});
            f->phase = f->request.ticket.frame.kind == rt::FrameKind::Context ? Phase::Retiring
                                                                              : Phase::Result;
        }
        if (events_.empty()) return {};
        auto value = std::move(events_.front());
        events_.pop_front();
        return value;
    }

    void drain() {
        migration_.drain();
        CUDA_CHECK(cudaStreamSynchronize(context_stream_.stream()));
        device_.synchronize();
    }

    RankMemoryUsage observe_resources() const {
        RankMemoryUsage result;
        result.allocations.workspace_device_bytes =
            compute_.source.size() + compute_.destination.size() + context_.source.size() +
            context_.destination.size() + peer_staging_.size();
        result.workspace.required_peak_bytes    = std::max(lifetime_peak_, peak_bytes_);
        result.workspace.measurement_peak_bytes = peak_bytes_;
        return result;
    }

    void reset_measurement_peaks() noexcept {
        lifetime_peak_ = std::max(lifetime_peak_, peak_bytes_);
        peak_bytes_    = 0;
    }

    MemorySpan input_storage() const noexcept { return {}; }
    bool can_commit(rt::ExecutionTicket) const noexcept { return false; }

private:
    enum class Phase { Empty, Running, Decision, AfterDecision, Result, Retiring };

    struct Frame {
        Frame(DeviceContext& device, std::size_t bytes)
            : source(device.device(), bytes), destination(device.device(), bytes), input(bytes),
              output(bytes), done(device) {}

        DeviceBuffer source, destination;
        PinnedHostBuffer input, output;
        CudaCompletionEvent done;
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        CommunicationGraphWork communication;
        rt::ExecutionRequest<Types> request;
        rt::CommandSequence command;
        Phase phase    = Phase::Empty;
        bool cancelled = false;
        std::chrono::steady_clock::time_point ready_at;
        std::size_t input_bytes = 0, output_bytes = 0;
    };

    Frame& frame(rt::FrameId id) { return id.kind == rt::FrameKind::Compute ? compute_ : context_; }

    Frame& find(rt::ExecutionTicket ticket) {
        auto& f = frame(ticket.frame);
        require(f.request.ticket == ticket, "stale fixture ticket");
        return f;
    }

    void start_peer(Frame& f) {
        auto* input = static_cast<std::uint8_t*>(f.input.data());
        for (std::size_t i = 0; i < kContextBytes; ++i) input[i] = context_byte(i, group_.rank());
        CUDA_CHECK(cudaMemcpyAsync(f.source.data(), f.input.data(), kContextBytes,
                                   cudaMemcpyHostToDevice, device_.stream()));
        migration_.submit(f.request.work.actions);
        CUDA_CHECK(cudaMemcpyAsync(f.output.data(), f.source.data(), kContextBytes,
                                   cudaMemcpyDeviceToHost, context_stream_.stream()));
        f.done.record(context_stream_.stream());
    }

    void verify_peer(const Frame& f) {
        require(migration_.ready(), "Context peer result preceded transfer completion");
        const auto& work = f.request.work;
        std::vector<std::uint8_t> expected(kContextBytes);
        for (std::size_t i = 0; i < expected.size(); ++i)
            expected[i] = context_byte(i, group_.rank());
        for (std::size_t i = 0; i < work.count; ++i) {
            const auto source = work.operation == Operation::ContextCopy ? i
                                : i < 111                                ? 64 + i
                                : i < 713                                ? 512 + i - 111
                                                                         : 2048 + i - 713;
            const auto destination =
                work.operation == Operation::ContextCopy || i < 317 ? 8192 + i : 9200 + i - 317;
            expected[destination] = context_byte(source, 1 - group_.rank());
        }
        require(std::memcmp(expected.data(), f.output.data(), expected.size()) == 0,
                "Context peer copy changed payload or untouched bytes");
        std::size_t bytes = 0, operations = 0;
        for (const auto& observed : migration_.observations()) {
            require(observed.direction == rt::ContextTransferDirection::PeerDeviceToDevice &&
                        observed.rank == group_.rank() && observed.peer &&
                        observed.elapsed_ns > 0 &&
                        observed.peer->source_rank != observed.peer->destination_rank &&
                        observed.peer->source_rank < 2 && observed.peer->destination_rank < 2,
                    "Context peer transfer observation lost its endpoints or elapsed time");
            bytes += observed.work.payload_bytes;
            operations += observed.work.copy_operations;
        }
        require(bytes == 2 * work.count, "Context peer transfer byte accounting differs");
        require(operations == 2 * (1 + (work.count - 1) / kPeerChunkBytes),
                "Context peer transfer chunk accounting differs");
    }

    void fill(Frame& f) {
        const auto& w           = f.request.work;
        const auto input_count  = w.count * (w.operation == Operation::Scatter ? group_.size() : 1);
        const auto output_count = w.count * (w.operation == Operation::Gather ? group_.size() : 1);
        f.input_bytes           = input_count * dtype_size(w.dtype);
        f.output_bytes          = output_count * dtype_size(w.dtype);
        peak_bytes_             = std::max(peak_bytes_, f.input_bytes + f.output_bytes);
        require(f.input_bytes <= f.input.size() && f.output_bytes <= f.output.size(),
                "fixture buffers are too small");
        for (std::size_t i = 0; i < input_count; ++i) {
            const auto value = static_cast<float>(i % 7 + group_.rank() + 1);
            switch (w.dtype) {
            case DType::FP32:
                static_cast<float*>(f.input.data())[i] = value;
                break;
            case DType::BF16:
                static_cast<__nv_bfloat16*>(f.input.data())[i] = __float2bfloat16(value);
                break;
            case DType::U32:
                static_cast<std::uint32_t*>(f.input.data())[i] =
                    i % group_.size() == group_.rank() ? 0x80008000U + i : 0;
                break;
            case DType::U64:
                static_cast<std::uint64_t*>(f.input.data())[i] =
                    (group_.rank() == 0 ? (1ULL << 63) : 0) + i;
                break;
            case DType::U8:
                static_cast<std::uint8_t*>(f.input.data())[i] = (i + group_.rank()) % 256;
                break;
            default:
                throw std::logic_error("unsupported fixture dtype");
            }
        }
        if (w.operation == Operation::Broadcast)
            CUDA_CHECK(cudaMemcpyAsync(f.destination.data(), f.input.data(), f.input_bytes,
                                       cudaMemcpyHostToDevice, device_.stream()));
    }

    void collective(Frame& f) {
        const auto& w        = f.request.work;
        auto source          = Tensor(f.source.span(), w.dtype,
                                      {static_cast<int>(f.input_bytes / dtype_size(w.dtype))});
        auto destination     = Tensor(f.destination.span(), w.dtype,
                                      {static_cast<int>(f.output_bytes / dtype_size(w.dtype))});
        const auto execution = device_.execution_view();
        switch (w.operation) {
        case Operation::Sum:
        case Operation::Words:
            ops::all_reduce(source, destination, dist::Reduction::Sum, group_, execution);
            break;
        case Operation::Maximum:
            ops::all_reduce(source, destination, dist::Reduction::Max, group_, execution);
            break;
        case Operation::Gather:
            ops::all_gather(source, destination, group_, execution);
            break;
        case Operation::Scatter:
            ops::reduce_scatter(source, destination, dist::Reduction::Sum, group_, execution);
            break;
        case Operation::Broadcast:
            ops::broadcast(destination, group_.size() - 1, group_, execution);
            break;
        case Operation::Exchange: {
            require(group_.size() == 2, "exchange fixture requires two ranks");
            const dist::PeerTransfer transfer{1 - group_.rank(),
                                              f.source.span().subspan(0, f.input_bytes),
                                              f.destination.span().subspan(0, f.output_bytes)};
            group_.exchange({&transfer, 1}, execution);
            break;
        }
        default:
            throw std::logic_error("invalid fixture collective");
        }
    }

    void verify(const Frame& f) {
        const auto& w    = f.request.work;
        const auto count = f.output_bytes / dtype_size(w.dtype);
        for (std::size_t i = 0; i < count; ++i) {
            if (w.dtype == DType::U32) {
                require(static_cast<const std::uint32_t*>(f.output.data())[i] == 0x80008000U + i,
                        "PLE word reduction changed represented bits");
                continue;
            }
            if (w.dtype == DType::U64) {
                require(static_cast<const std::uint64_t*>(f.output.data())[i] == (1ULL << 63) + i,
                        "unsigned MAX reduction differs");
                continue;
            }
            if (w.dtype == DType::U8) {
                require(static_cast<const std::uint8_t*>(f.output.data())[i] ==
                            (i + 1 - group_.rank()) % 256,
                        "point-to-point payload differs");
                continue;
            }
            float expected = 0;
            if (w.operation == Operation::Gather)
                expected = (i % w.count) % 7 + (i / w.count) + 1;
            else if (w.operation == Operation::Broadcast)
                expected = i % 7 + group_.size();
            else {
                const auto index =
                    w.operation == Operation::Scatter ? group_.rank() * w.count + i : i;
                for (std::uint32_t rank = 0; rank < group_.size(); ++rank)
                    expected += index % 7 + rank + 1;
            }
            const float actual =
                w.dtype == DType::FP32
                    ? static_cast<const float*>(f.output.data())[i]
                    : __bfloat162float(static_cast<const __nv_bfloat16*>(f.output.data())[i]);
            require(actual == expected,
                    "collective differs from independent rank/element reference");
        }
    }

    dist::WorkerConnection& connection_;
    DeviceContext& device_;
    const dist::Group& group_;
    Frame compute_, context_;
    DeviceBuffer state_;
    CudaStream context_stream_;
    DeviceBuffer peer_staging_;
    ctx::ContextStorage storage_;
    ctx::ContextMigration migration_;
    std::uint64_t state_value_ = 0;
    std::size_t lifetime_peak_ = 0;
    std::size_t peak_bytes_    = 0;
    std::deque<rt::ExecutionEvent<Types>> events_;
};

dist::CommunicationPolicy communication_policy(std::string_view name) {
    if (name == "nccl") return dist::CommunicationPolicy::Nccl;
    if (name == "auto") return dist::CommunicationPolicy::Auto;
    if (name == "native") return dist::CommunicationPolicy::Native;
    throw std::invalid_argument("execution fixture backend must be nccl, native or auto");
}

void check_collective_windows(dist::WorkerConnection& connection) {
    auto& device                = connection.device();
    const auto& group           = connection.communication().group(0);
    constexpr unsigned capacity = (1U << 20) + 3;
    PinnedHostBuffer host(2 * capacity * sizeof(__nv_bfloat16));
    DeviceBuffer data(device.device(), host.size());
    auto* input          = static_cast<__nv_bfloat16*>(host.data());
    const auto reference = [](unsigned i, unsigned rank, unsigned round) {
        constexpr std::uint16_t edges[2][10] = {
            {0x0000, 0x8000, 0x0001, 0x007f, 0x0080, 0x3f80, 0x3f81, 0x7f7f, 0xbf80, 0x3f80},
            {0x8000, 0x0000, 0x0001, 0x0001, 0x8080, 0x3b80, 0x3b80, 0x7f7f, 0x3f80, 0xbb80}};
        if (i < 10) return __ushort_as_bfloat16(edges[rank][i]);
        const auto sign     = (i + rank + round) % 3 == 0 ? 0x8000U : 0;
        const auto exponent = 118 + (i * 7 + rank * 11 + round) % 20;
        const auto mantissa = (i * 13 + rank * 19 + round * 7) & 127U;
        return __ushort_as_bfloat16(sign | exponent << 7 | mantissa);
    };
    const auto run = [&](unsigned count, bool gather, bool graph, bool broadcast) {
        auto output     = Tensor(data.span(), DType::BF16, {int(count * (gather ? 2 : 1))});
        auto source     = gather ? output.slice(0, group.rank() * count, count) : output;
        const auto call = [&] {
            if (gather)
                ops::all_gather(source, output, group, device.execution_view());
            else if (broadcast)
                ops::broadcast(output, 0, group, device.execution_view());
            else
                ops::all_reduce(source, output, dist::Reduction::Sum, group,
                                device.execution_view());
        };
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        if (graph) {
            definition.capture(device.stream(), call);
            executable.instantiate(definition);
        }
        connection.communication().set_active(true);
        CudaCompletionEvent done(device);
        for (unsigned round = 0; round < (count > 65539 ? 3U : 7U); ++round) {
            for (unsigned i = 0; i < count; ++i) input[i] = reference(i, group.rank(), round);
            CUDA_CHECK(cudaMemcpyAsync(source.data, input, count * sizeof(*input),
                                       cudaMemcpyHostToDevice, device.stream()));
            if (graph)
                executable.launch(device.stream());
            else
                call();
            CUDA_CHECK(cudaMemcpyAsync(host.data(), output.data, output.bytes(),
                                       cudaMemcpyDeviceToHost, device.stream()));
            done.record(device.stream());
            while (!done.ready()) {
                connection.communication().check();
                std::this_thread::yield();
            }
            for (unsigned i = 0; i < unsigned(output.numel()); ++i) {
                const auto expected =
                    gather      ? reference(i % count, i / count, round)
                    : broadcast ? reference(i, 0, round)
                                : __float2bfloat16(__bfloat162float(reference(i, 0, round)) +
                                                   __bfloat162float(reference(i, 1, round)));
                require(__bfloat16_as_ushort(input[i]) == __bfloat16_as_ushort(expected),
                        "collective window/replay differs from represented-input reference");
            }
        }
        connection.communication().set_active(false);
    };
    run(3, false, false, false);
    run(4097, false, true, false);
    run(capacity, false, true, false);
    run(16385, true, true, false);
    run(capacity, true, true, false);
    run(capacity, false, true, true);
    {
        constexpr int count = 37;
        Tensor all(data.span(), DType::I64, {count * 2});
        auto local = all.slice(0, group.rank() * count, count);
        auto* bits = static_cast<std::uint64_t*>(host.data());
        for (unsigned i = 0; i < count; ++i) bits[i] = (1ULL << 63) + (group.rank() << 20) + i;
        CUDA_CHECK(cudaMemcpyAsync(local.data, bits, local.bytes(), cudaMemcpyHostToDevice,
                                   device.stream()));
        ops::all_gather(local, all, group, device.execution_view());
        device.synchronize();
        data.copy_to_host(bits, all.bytes());
        for (unsigned i = 0; i < 2 * count; ++i)
            require(bits[i] == (1ULL << 63) + ((i / count) << 20) + i % count,
                    "candidate all-gather changed represented bits");
    }
    {
        constexpr int count = 35;
        auto* words         = static_cast<std::uint32_t*>(host.data());
        for (unsigned i = 0; i < count; ++i)
            words[i] = group.rank() == 0 ? UINT32_MAX - i : 2 * i + 3;
        data.copy_from_host(words, count * sizeof(*words));
        Tensor values(data.span(), DType::U32, {count});
        ops::all_reduce(values, values, dist::Reduction::Sum, group, device.execution_view());
        device.synchronize();
        data.copy_to_host(words, values.bytes());
        for (unsigned i = 0; i < count; ++i)
            require(words[i] == i + 2, "U32 sum did not preserve modular integer arithmetic");
    }
}

template <class T>
void check_reductions(dist::WorkerConnection& connection, DType dtype) {
    const auto& group = connection.communication().group(0);
    auto& device      = connection.device();
    const int count   = std::is_same_v<T, float> ? 262147 : 37;
    const auto value  = [](unsigned i, unsigned rank) -> T {
        if constexpr (std::is_integral_v<T>) {
            using U      = std::make_unsigned_t<T>;
            const U bits = rank ? U(i * 7 + 3) : U(std::numeric_limits<U>::max() - i * 3);
            return std::bit_cast<T>(bits);
        } else {
            return T(float(int((i * 7 + rank * 3) % 41) - 20) * .25f);
        }
    };
    std::vector<T> input(count * 2), actual(count);
    for (unsigned i = 0; i < input.size(); ++i) input[i] = value(i, group.rank());
    DeviceBuffer source(device.device(), input.size() * sizeof(T));
    DeviceBuffer output(device.device(), actual.size() * sizeof(T));
    source.copy_from_host(input.data(), source.size());
    for (const auto reduction : {dist::Reduction::Sum, dist::Reduction::Max}) {
        for (const auto operation :
             {dist::Collective::AllReduce, dist::Collective::ReduceScatter}) {
            const dist::CollectiveCall call{operation, dtype, std::size_t(count), reduction};
            group.enqueue(call, source.data(), output.data(), device.execution_view());
            device.synchronize();
            output.copy_to_host(actual.data(), output.size());
            for (unsigned i = 0; i < actual.size(); ++i) {
                const auto index =
                    i + (operation == dist::Collective::ReduceScatter ? group.rank() * count : 0);
                const auto a = value(index, 0), b = value(index, 1);
                T expected;
                if (reduction == dist::Reduction::Max)
                    expected = a > b ? a : b;
                else if constexpr (std::is_integral_v<T>) {
                    using U     = std::make_unsigned_t<T>;
                    const U sum = U(a) + U(b);
                    expected    = std::bit_cast<T>(sum);
                } else
                    expected = T(float(a) + float(b));
                require(std::memcmp(&actual[i], &expected, sizeof(T)) == 0,
                        "reduction differs from mathematical reference");
            }
        }
    }
}

void check_peer_directions(dist::WorkerConnection& connection) {
    auto& device                = connection.device();
    const auto& group           = connection.communication().group(0);
    constexpr std::size_t bytes = (3U << 20) + 7;
    DeviceBuffer send(device.device(), bytes), receive(device.device(), bytes);
    bool rejected = false;
    const dist::PeerTransfer alias{1 - group.rank(), send.span(), send.span()};
    try {
        group.exchange({&alias, 1}, device.execution_view());
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "peer exchange accepted overlapping send and receive buffers");
    const auto run = [&](const dist::Group& transport, std::size_t tx, std::size_t rx,
                         bool separate) {
        std::vector<std::byte> input(tx);
        const auto value = [](std::size_t i, unsigned rank, unsigned round) {
            return std::byte((i * 17 ^ (i >> 7) ^ (i >> 16) * 13 ^ rank * 0x53 ^ round * 23) & 255);
        };
        receive.fill();
        const auto exchange = [&](std::size_t s, std::size_t r) {
            const dist::PeerTransfer transfer{1 - group.rank(), send.span().subspan(0, s),
                                              receive.span().subspan(0, r)};
            transport.exchange({&transfer, 1}, device.execution_view());
        };
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        definition.capture(device.stream(), [&] {
            if (separate) {
                exchange(0, rx);
                exchange(tx, 0);
            } else
                exchange(tx, rx);
        });
        executable.instantiate(definition);
        for (unsigned replay = 0; replay < 3; ++replay) {
            for (std::size_t i = 0; i < tx; ++i) input[i] = value(i, group.rank(), replay);
            send.copy_from_host(input.data(), tx);
            executable.launch(device.stream());
            device.synchronize();
            std::vector<std::byte> actual(rx);
            receive.copy_to_host(actual.data(), rx);
            for (std::size_t i = 0; i < rx; ++i)
                require(actual[i] == value(i, 1 - group.rank(), replay),
                        "asymmetric peer exchange lost payload or generation");
        }
    };
    connection.communication().set_active(true);
    run(group, group.rank() ? 13 : bytes, group.rank() ? bytes : 13, group.rank() == 1);
    const auto& peer_only = connection.communication().group(1);
    run(peer_only, group.rank() ? bytes : 0, group.rank() ? 0 : bytes, false);
    run(peer_only, group.rank() ? 393219 : bytes, group.rank() ? bytes : 393219, false);
    connection.communication().set_active(false);
}

void check_varlen_all_to_all(dist::WorkerConnection& connection,
                             dist::CommunicationPolicy policy) {
    constexpr std::size_t kMaxPeer = 2U << 20;
    const auto& group              = connection.communication().group(0);
    auto& device                   = connection.device();
    const unsigned rank            = group.rank();
    const unsigned peer            = 1U - rank;

    DeviceBuffer send(device.device(), 2 * kMaxPeer);
    DeviceBuffer recv(device.device(), 2 * kMaxPeer);
    DeviceBuffer send_bytes_dev(device.device(), 2 * sizeof(std::uint64_t));
    DeviceBuffer recv_bytes_dev(device.device(), 2 * sizeof(std::uint64_t));
    DeviceBuffer send_offsets_dev(device.device(), 2 * sizeof(std::uint64_t));
    DeviceBuffer recv_offsets_dev(device.device(), 2 * sizeof(std::uint64_t));
    send.fill(0);
    recv.fill(0);

    struct Round {
        std::size_t r0_bytes;
        std::size_t r1_bytes;
        std::size_t r0_send_off;
        std::size_t r1_send_off;
        std::size_t r0_recv_off;
        std::size_t r1_recv_off;
    };
    const std::array<Round, 10> rounds{{
        {0, 0, 0, 0, 0, 0},
        {16, 0, 0, 0, 0, 0},
        {0, 131072, 0, 0, 0, 0},
        {17, 4097, 0, 0, 0, 0},
        {8192, 8193, 0, 0, 0, 0},
        {65536, 65537, 0, 0, 0, 0},
        {262144, 524288, 0, 0, 0, 0},
        {1048576, 131073, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0},
        {4096, 8192, 65536, 131072, 131072, 65536},
    }};

    const auto payload_byte = [](std::size_t i, unsigned src_rank, std::size_t round) {
        return std::byte(
            (i * 29U ^ (i >> 6) ^ (i >> 15) * 19U ^ src_rank * 0x6dU ^ round * 37U ^ 0xa5U) & 255U);
    };

    dist::DeviceVarlenAllToAll desc;
    desc.send_base              = send.data();
    desc.recv_base              = recv.data();
    desc.send_peer_stride       = kMaxPeer;
    desc.recv_peer_stride       = kMaxPeer;
    desc.send_offsets_dev       = static_cast<const std::uint64_t*>(send_offsets_dev.data());
    desc.recv_offsets_dev       = static_cast<const std::uint64_t*>(recv_offsets_dev.data());
    desc.send_bytes_dev         = static_cast<const std::uint64_t*>(send_bytes_dev.data());
    desc.recv_bytes_dev         = static_cast<std::uint64_t*>(recv_bytes_dev.data());
    desc.max_peer_send_bytes    = kMaxPeer;
    desc.max_peer_receive_bytes = kMaxPeer;

    connection.communication().set_active(true);

    if (policy == dist::CommunicationPolicy::Nccl) {
        // Verify NCCL backend rejects CUDA Graph capture at its own boundary!
        bool rejected = false;
        try {
            DecodeGraphDefinition def;
            def.capture(device.stream(),
                        [&] { group.variable_all_to_all(desc, device.execution_view()); });
        } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "NCCL backend must reject CUDA Graph capture for variable_all_to_all");
    }

    DecodeGraphDefinition def;
    DecodeGraphExecutable exec;
    CommunicationGraphWork graph_work;
    const bool use_graph = (policy != dist::CommunicationPolicy::Nccl);
    if (use_graph) {
        group.record_graph(graph_work, [&] {
            def.capture(device.stream(),
                        [&] { group.variable_all_to_all(desc, device.execution_view()); });
        });
        exec.instantiate(def);
    }

    for (std::size_t idx = 0; idx < rounds.size(); ++idx) {
        const auto& rd           = rounds[idx];
        const std::size_t tx     = rank == 0 ? rd.r0_bytes : rd.r1_bytes;
        const std::size_t rx     = rank == 0 ? rd.r1_bytes : rd.r0_bytes;
        const std::size_t tx_off = std::size_t(peer) * kMaxPeer + (rank == 0 ? rd.r0_send_off : rd.r1_send_off);
        const std::size_t rx_off = std::size_t(peer) * kMaxPeer + (rank == 0 ? rd.r0_recv_off : rd.r1_recv_off);

        std::array<std::uint64_t, 2> sb{0, 0}, rb{0xdeadbeefULL, 0xdeadbeefULL}, so{0, 0}, ro{0, 0};
        sb[peer] = tx;
        so[peer] = tx_off;
        ro[peer] = rx_off;
        send_bytes_dev.copy_from_host(sb.data(), sizeof(sb));
        recv_bytes_dev.copy_from_host(rb.data(), sizeof(rb));
        send_offsets_dev.copy_from_host(so.data(), sizeof(so));
        recv_offsets_dev.copy_from_host(ro.data(), sizeof(ro));

        if (tx > 0) {
            std::vector<std::byte> host_tx(tx);
            for (std::size_t i = 0; i < tx; ++i) host_tx[i] = payload_byte(i, rank, idx);
            CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(send.data()) + tx_off, host_tx.data(), tx,
                                  cudaMemcpyHostToDevice));
        }
        if (rx > 0)
            CUDA_CHECK(cudaMemset(static_cast<std::byte*>(recv.data()) + rx_off, 0x3c, rx));

        if (use_graph) {
            exec.launch(device.stream());
            group.replayed(graph_work);
        } else {
            group.variable_all_to_all(desc, device.execution_view());
        }
        device.synchronize();

        std::array<std::uint64_t, 2> got_rb{};
        recv_bytes_dev.copy_to_host(got_rb.data(), sizeof(got_rb));
        require(got_rb[peer] == rx, "variable_all_to_all recv_bytes_dev mismatch");
        if (rx > 0) {
            std::vector<std::byte> got(rx);
            CUDA_CHECK(cudaMemcpy(got.data(), static_cast<const std::byte*>(recv.data()) + rx_off,
                                  rx, cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < rx; ++i)
                require(got[i] == payload_byte(i, peer, idx),
                        "variable_all_to_all payload corruption");
        }
    }

    // Also test non-Graph direct call with stride-based addressing (offsets == nullptr) on Native.
    if (use_graph) {
        dist::DeviceVarlenAllToAll direct = desc;
        direct.send_offsets_dev           = nullptr;
        direct.recv_offsets_dev           = nullptr;
        const std::size_t tx              = rank == 0 ? 12345U : 54321U;
        const std::size_t rx              = rank == 0 ? 54321U : 12345U;
        std::array<std::uint64_t, 2> sb{0, 0}, rb{0, 0};
        sb[peer] = tx;
        send_bytes_dev.copy_from_host(sb.data(), sizeof(sb));
        recv_bytes_dev.copy_from_host(rb.data(), sizeof(rb));
        std::vector<std::byte> host_tx(tx);
        for (std::size_t i = 0; i < tx; ++i) host_tx[i] = payload_byte(i, rank, 99);
        CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(send.data()) + std::size_t(peer) * kMaxPeer,
                              host_tx.data(), tx, cudaMemcpyHostToDevice));
        group.variable_all_to_all(direct, device.execution_view());
        device.synchronize();
        recv_bytes_dev.copy_to_host(rb.data(), sizeof(rb));
        require(rb[peer] == rx, "direct stride variable_all_to_all recv_bytes_dev mismatch");
        std::vector<std::byte> got(rx);
        CUDA_CHECK(cudaMemcpy(got.data(),
                              static_cast<const std::byte*>(recv.data()) +
                                  std::size_t(peer) * kMaxPeer,
                              rx, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < rx; ++i)
            require(got[i] == payload_byte(i, peer, 99),
                    "direct stride variable_all_to_all payload corruption");
    }

    connection.communication().set_active(false);
}

int worker(dist::CommunicationPolicy policy) {
    auto bootstrap = dist::read_worker_bootstrap();
    std::cerr << dist::rank_description(bootstrap.identity) << '\n';
    dist::WorkerConnection connection(std::move(bootstrap));
    try {
        const auto& group = connection.communication().group(0);
        std::array requirements{
            dist::GroupRequirements{
                0,
                {{dist::Collective::AllReduce, DType::FP32, 1, 4096},
                 {dist::Collective::AllReduce, DType::BF16, 1, (1U << 20) + 3},
                 {dist::Collective::AllReduce, DType::U32, 1, 4096},
                 {dist::Collective::AllReduce, DType::U64, 1, 4096, 1, dist::Reduction::Max},
                 {dist::Collective::AllGather, DType::FP32, 1, 4096},
                 {dist::Collective::AllGather, DType::BF16, 1, (1U << 20) + 3},
                 {dist::Collective::AllGather, DType::I64, 1, 4096},
                 {dist::Collective::ReduceScatter, DType::FP32, 1, 4096},
                 {dist::Collective::Broadcast, DType::BF16, 1, 4096, 1, dist::Reduction::Sum,
                  group.size() - 1},
                 {dist::Collective::Broadcast, DType::BF16, 1, (1U << 20) + 3, 1,
                  dist::Reduction::Sum, 0}},
                {{1 - group.rank(), (3U << 20) + 7, (3U << 20) + 7}},
                dist::VariableAllToAllRequirement{2U << 20, 2U << 20}},
            ctx::peer_communication_requirements(connection.communication().group(1),
                                                 (3U << 20) + 7),
            dist::GroupRequirements{2,
                                    {},
                                    {{1 - group.rank(), group.rank() == 0 ? 1024U : 0U,
                                      group.rank() == 1 ? 512U : 0U}}}};
        for (const auto dtype : {DType::BF16, DType::FP16, DType::FP32, DType::I8, DType::U8,
                                 DType::I32, DType::U32, DType::I64, DType::U64})
            for (const auto op : {dist::Collective::AllReduce, dist::Collective::ReduceScatter})
                for (const auto reduction : {dist::Reduction::Sum, dist::Reduction::Max})
                    requirements[0].collectives.push_back({op, dtype, 1, 262147, 1, reduction});
        if (!dist::prepare_communication(connection, requirements, policy)) {
            connection.shutdown();
            return 0;
        }
        check_collective_windows(connection);
        check_reductions<__nv_bfloat16>(connection, DType::BF16);
        check_reductions<__half>(connection, DType::FP16);
        check_reductions<float>(connection, DType::FP32);
        check_reductions<std::int8_t>(connection, DType::I8);
        check_reductions<std::uint8_t>(connection, DType::U8);
        check_reductions<std::int32_t>(connection, DType::I32);
        check_reductions<std::uint32_t>(connection, DType::U32);
        check_reductions<std::int64_t>(connection, DType::I64);
        check_reductions<std::uint64_t>(connection, DType::U64);
        check_peer_directions(connection);
        check_varlen_all_to_all(connection, policy);
        {
            DeviceBuffer value(connection.device().device(), 257);
            value.fill(group.rank() == 0 ? 0x5a : 0);
            const dist::PeerTransfer transfer{1 - group.rank(),
                                              group.rank() == 0 ? value.span() : ConstMemorySpan{},
                                              group.rank() == 1 ? value.span() : MemorySpan{}};
            connection.communication().group(2).exchange({&transfer, 1},
                                                         connection.device().execution_view());
            connection.device().synchronize();
            std::array<std::uint8_t, 257> actual;
            value.copy_to_host(actual.data(), actual.size());
            require(std::all_of(actual.begin(), actual.end(), [](auto x) { return x == 0x5a; }),
                    "one-way peer communication lost its payload");
        }
        {
            Program program(connection);
            connection.send(wire::Kind::Ready);
            rt::WorkerLoop<Types, Program, Codec> loop(connection, program, {});
            while (loop.advance()) loop.wait_next();
        }
        // A periodic resource sample may already be in flight when Shutdown reaches a rank.
        RankSnapshot final_sample;
        final_sample.rank = connection.bootstrap().identity.rank;
        final_sample.node = connection.bootstrap().identity.node;
        wire::Encoder sample;
        rt::protocol::encode(sample, final_sample);
        connection.send(wire::Kind::Observation, std::move(sample).take(), false);
        connection.shutdown();
        return 0;
    } catch (const std::exception& error) {
        connection.fail(error.what());
        throw;
    }
}

using Executor = rt::DistributedExecutor<Types, Codec>;

void run(Executor& executor, Work work, std::uint64_t& expected_state, bool cancel = false) {
    const auto kind =
        context_operation(work.operation) ? rt::FrameKind::Context : rt::FrameKind::Compute;
    work.await_cancel = cancel && kind == rt::FrameKind::Context;
    auto reservation  = executor.try_reserve(kind);
    require(bool(reservation), "execution frame was not retired");
    const auto ticket = executor.submit(std::move(*reservation), work);
    require(!executor.try_reserve(kind), "submitted frame was released before retirement");
    if (cancel) executor.discard(ticket);
    bool result = false, retired = false;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!retired) {
        require(std::chrono::steady_clock::now() < until, "distributed execution test timed out");
        if (auto event = executor.poll()) {
            if (const auto* failure = std::get_if<rt::ExecutionFailed>(&*event))
                throw std::runtime_error(failure->message);
            if (std::holds_alternative<rt::DecisionNeeded>(*event))
                executor.supply(ticket, {0, {{0, 1, 0, {1}}}});
            if (const auto* output = std::get_if<rt::ResultReady<Types>>(&*event)) {
                require(!cancel, "cancelled execution published a result");
                require(output->result.state == expected_state,
                        "committed state differs across transactions");
                result = true;
                if (kind == rt::FrameKind::Compute) {
                    (void)executor.commit(ticket, {1});
                    ++expected_state;
                    require(!executor.try_reserve(kind),
                            "frame was released before distributed retirement");
                }
            }
            if (std::holds_alternative<rt::DeviceRetired>(*event)) retired = true;
        } else
            std::this_thread::yield();
    }
    require(cancel || result, "execution retired without a result");
}

void run_compute_with_context(Executor& executor, std::uint64_t& expected_state) {
    auto context = executor.try_reserve(rt::FrameKind::Context);
    auto compute = executor.try_reserve(rt::FrameKind::Compute);
    require(context && compute, "overlapping execution requires both idle frames");
    const std::array tickets{
        executor.submit(std::move(*context), {Operation::ContextScatter, DType::U8, 1537}),
        executor.submit(std::move(*compute), {Operation::Sum, DType::FP32, 257})};
    std::array<bool, 2> results{}, retired{};
    bool committed   = false;
    const auto index = [&](rt::ExecutionTicket ticket) {
        require(ticket == tickets[0] || ticket == tickets[1], "unexpected overlapping ticket");
        return ticket == tickets[0] ? 0U : 1U;
    };
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!retired[0] || !retired[1]) {
        require(std::chrono::steady_clock::now() < until,
                "overlapping compute and Context execution timed out");
        if (auto event = executor.poll()) {
            if (const auto* failure = std::get_if<rt::ExecutionFailed>(&*event))
                throw std::runtime_error(failure->message);
            if (const auto* output = std::get_if<rt::ResultReady<Types>>(&*event)) {
                require(output->result.state == expected_state,
                        "overlapping execution observed inconsistent committed state");
                results[index(output->ticket)] = true;
            }
            if (const auto* completed = std::get_if<rt::DeviceRetired>(&*event)) {
                const auto slot = index(completed->ticket);
                require(results[slot], "overlapping execution retired before its result");
                retired[slot] = true;
            }
            // Both operations observe the old fixture state; commit after both rank results.
            if (!committed && results[0] && results[1]) {
                (void)executor.commit(tickets[1], {1});
                ++expected_state;
                committed = true;
            }
        } else
            std::this_thread::yield();
    }
    require(committed && !executor.has_pending_work(),
            "overlapping execution did not retire both frames");
}

int coordinator(int argc, char** argv) {
    require((argc == 3 || argc == 5) && std::string_view(argv[1]) == "--config",
            "usage: ninfer_distributed_execution_test --config FILE");
    const auto deployment = product::read_deployment_file(argv[2]);
    dist::ExecutionTopology topology;
    topology.plan        = 1;
    topology.output_rank = 0;
    const auto size      = static_cast<std::uint32_t>(deployment.ranks.size());
    require(size == 2, "this integration fixture requires two workers");
    topology.ranks.resize(size);
    for (const auto& r : deployment.ranks)
        topology.ranks[r.rank] = {r.rank,         r.node,         0,  r.device,
                                  {r.rank, size}, {r.rank, size}, {}, {}};
    topology.groups.push_back({0, {0, 1}});
    topology.groups.push_back({1, {0, 1}, dist::GroupUsage::PeerExchange});
    topology.groups.push_back({2, {0, 1}, dist::GroupUsage::PeerExchange});
    topology.groups.push_back({3, {0, 1}}); // Logical group without a communication requirement.
    topology.roles = {{"tp", 0}, {"ep", 0}, {"context", 1}};
    const std::string backend =
        argc == 5 && std::string_view(argv[3]) == "--backend" ? argv[4] : "nccl";
    const auto policy = communication_policy(backend);
    const std::array<std::string, 3> arguments{"--worker", "--backend", backend};
    const auto prepare = [&] {
        auto group = std::make_unique<dist::ExecutionGroup>(
            deployment, topology,
            ninfer::StartupObserver{[](const auto&) { throw std::runtime_error("log failure"); }},
            [](auto, auto line) { std::cerr << line << '\n'; }, arguments);
        dist::prepare_communication(*group, std::chrono::seconds(60));
        std::size_t ready = 0;
        const auto until  = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (ready != size) {
            require(std::chrono::steady_clock::now() < until, "worker preparation timed out");
            if (auto message = group->poll()) {
                require(message->message.kind == wire::Kind::Ready,
                        "unexpected fixture preparation response");
                ++ready;
            } else {
                std::this_thread::yield();
            }
        }
        return group;
    };
    Executor executor(prepare(), {1, 1}, {}, 1);
    executor.bind_to_current_thread();
    std::uint64_t state = 0;
    for (auto work : std::vector<Work>{{},
                                       {Operation::Sum, DType::BF16, 2560},
                                       {Operation::Words, DType::U32, 129},
                                       {Operation::Maximum, DType::U64, 37},
                                       {Operation::Gather, DType::FP32, 17},
                                       {Operation::Scatter, DType::FP32, 19},
                                       {Operation::Broadcast, DType::BF16, 32},
                                       {Operation::Exchange, DType::U8, 97},
                                       {Operation::Sum, DType::BF16, 128, true},
                                       {Operation::Sum, DType::FP32, 64, false, true},
                                       {Operation::Sum, DType::FP32, 64, false, false, true}})
        run(executor, work, state);
    run(executor, {Operation::Sum, DType::FP32, 64, false, true, true}, state, true);
    run(executor, {Operation::State, DType::U64, 1}, state);
    run(executor, {Operation::State, DType::U64, 1, false, false, false, -1, 1}, state);
    run(executor, {Operation::ContextCopy, DType::U8, 97}, state);
    run(executor, {Operation::ContextCopy, DType::U8, 1537}, state);
    run(executor, {Operation::ContextScatter, DType::U8, 1537}, state);
    run(executor, {Operation::ContextScatter, DType::U8, 1537, false, false, true}, state, true);
    run(executor, {Operation::ContextCopy, DType::U8, 97}, state);
    run_compute_with_context(executor, state);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::any_of(executor.observations().begin(), executor.observations().end(),
                       [](const auto& r) { return !r.memory.workspace.measurement_peak_bytes; })) {
        require(std::chrono::steady_clock::now() < until, "rank observations did not arrive");
        (void)executor.poll();
        std::this_thread::yield();
    }
    for (const auto& rank : executor.observations())
        require(rank.memory.allocations.workspace_device_bytes ==
                    2 * (131072 + kContextBytes) + kPeerChunkBytes,
                "rank resource observation differs from owned buffers");
    executor.measure({rt::MeasurementAction::Reset});
    for (const auto& rank : executor.observations()) {
        if (policy != dist::CommunicationPolicy::Nccl)
            for (const auto& stats : rank.communication)
                require(std::all_of(stats.backends.begin(), stats.backends.end(),
                                    [](const auto& backend) {
                                        return backend.backend == CommunicationBackend::Native;
                                    }),
                        "native coverage left an unused NCCL backend initialized");
        const auto& group   = rank.communication.at(0);
        const auto expected = policy != dist::CommunicationPolicy::Nccl
                                  ? CommunicationBackend::Native
                                  : CommunicationBackend::Nccl;
        const auto found    = std::find_if(group.backends.begin(), group.backends.end(),
                                           [&](const auto& b) { return b.backend == expected; });
        require(found != group.backends.end() && found->graph.calls[0] == 4 &&
                    found->graph.payload_bytes[0] == 4 * 128 * sizeof(__nv_bfloat16),
                "communication observations lost backend identity or Graph replay work");
    }
    for (const auto& rank : executor.observations())
        require(rank.memory.workspace.measurement_peak_bytes == 0 &&
                    rank.memory.workspace.required_peak_bytes > 0,
                "measurement reset erased lifetime peaks or omitted a rank");
    for (int repetition = 0; repetition < 2; ++repetition) {
        executor.measure({rt::MeasurementAction::Begin});
        run(executor, {Operation::Sum, DType::FP32, 64}, state);
        executor.measure({rt::MeasurementAction::End});
        for (const auto& rank : executor.observations())
            require(rank.memory.workspace.measurement_peak_bytes > 0 &&
                        rank.memory.workspace.measurement_peak_bytes <=
                            rank.memory.workspace.required_peak_bytes,
                    "completed measurement omitted rank work or corrupted lifetime peaks");
    }
    executor.drain();
    for (const auto operation : {Operation::Sum, Operation::ContextScatter}) {
        Executor failing(prepare(), {1, 1}, {}, 1);
        failing.bind_to_current_thread();
        auto reservation = failing.try_reserve(
            context_operation(operation) ? rt::FrameKind::Context : rt::FrameKind::Compute);
        Work work;
        work.operation = operation;
        work.dtype     = DType::BF16;
        work.count     = 1537;
        work.fail_rank = 1;
        (void)failing.submit(std::move(*reservation), work);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        bool observed       = false;
        while (!observed) {
            require(std::chrono::steady_clock::now() < deadline,
                    "worker failure did not terminate the collective");
            if (auto event = failing.poll()) {
                if (const auto* failure = std::get_if<rt::ExecutionFailed>(&*event)) {
                    require(failure->message.find("rank 1") != std::string::npos &&
                                failure->message.find("injected rank execution failure") !=
                                    std::string::npos,
                            "worker failure lost its original diagnostic");
                    std::cout << "expected failure: " << failure->message << '\n';
                    observed = true;
                }
            } else
                std::this_thread::yield();
        }
        require(failing.failed(), "failed group still accepts work");
        failing.drain();
    }
    {
        auto unavailable                = deployment;
        unavailable.nodes.back().worker = "/ninfer-missing-worker";
        bool rejected                   = false;
        try {
            dist::ExecutionGroup missing(unavailable, topology, {}, {}, arguments);
        } catch (const std::exception& error) {
            rejected = true;
            require(std::string_view(error.what()).find("/ninfer-missing-worker") !=
                        std::string_view::npos,
                    "remote launch failure lost its executable path");
        }
        require(rejected, "failed remote launch was accepted");
        int status = 0;
        require(::waitpid(-1, &status, WNOHANG) == -1 && errno == ECHILD,
                "execution group left an unreaped child after failure");
    }
    std::cout << "distributed collectives, Context peer copies, graph, decisions, delayed commit, "
                 "cancellation and "
                 "retirement, and failed-rank abort passed\n";
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string_view(argv[1]) == "--worker" &&
            std::string_view(argv[2]) == "--backend")
            return worker(communication_policy(argv[3]));
        return coordinator(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
