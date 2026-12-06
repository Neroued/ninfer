#include "models/qwen4/program/ple_driver.h"
#include "models/qwen4/program/ple_pipeline.h"
#include "models/qwen4/program/resources.h"
#include <algorithm>

namespace ninfer::models::qwen4 {
namespace {
struct ProbeSlot {
    DeviceBuffer values;
    CudaCompletionEvent ready, consumed;

    ProbeSlot(DeviceContext& d, std::size_t bytes)
        : values(d.device(), bytes), ready(d), consumed(d) {}
};

StateFieldView tails(const Tensor& values, const Tensor& offsets) {
    constexpr auto bytes = 2 * sizeof(TokenId);
    return {{{values.data, values.bytes(), values.device}, offsets},
            {{{0, bytes, alignof(TokenId)}, DType::I32, {2, 1, 1, 1}}, 1, bytes}};
}
} // namespace

struct PleDriver::HostPle {
    const ple::RowGeometry row;
    std::uint32_t slot_capacity;
    CudaExecutionView cuda;
    CudaStream stream;
    PinnedHostBuffer handoff;
    std::unique_ptr<ple::UploadSlots> upload;
    std::unique_ptr<ple::PrepareService> prepare;
    std::vector<ProbeSlot> probe_slots;
    std::vector<ple::InputRow> inputs;
    std::vector<std::uint32_t> lengths;
    std::unique_ptr<PlePipeline> pipeline;

    HostPle(const execution::Parameters& p, const ExecutionPlan& plan, DeviceContext& d)
        : row(p.model.definition().ple_parameters().row), slot_capacity(plan.ple->max_positions),
          cuda(d.execution_view()), stream(d), handoff(plan.pinned_ple_handoff_bytes) {
        if (plan.graph_probe) {
            for (unsigned slot = 0; slot < 2; ++slot)
                probe_slots.emplace_back(d, slot_capacity * row.embedding_bytes());
        } else {
            upload            = std::make_unique<ple::UploadSlots>(d, slot_capacity, 2, row);
            const auto& table = p.model.ple_table();
            const auto make   = [&](const auto& source) {
                return std::make_unique<ple::PrepareService>(source, p.profile->config.text.eos,
                                                               *plan.ple, upload->host_slots());
            };
            if (const auto* host = std::get_if<ple::host::Table>(&table))
                prepare = make(*host);
            else
                prepare = make(*std::get<std::shared_ptr<const ple::disk::Table>>(table));
            if (prepare->memory_bytes() != plan.ple_prepare_bytes ||
                upload->memory().device_bytes != plan.ple_upload.device_bytes)
                throw std::logic_error("PLE allocated capacity differs from the execution plan");
            inputs.resize(plan.shape.max_concurrency);
            lengths.resize(plan.shape.max_concurrency);
        }
        pipeline = std::make_unique<PlePipeline>(plan.shape, d, d.execution_view(stream.stream()),
                                                 handoff.span(), upload.get(), prepare);
    }

    ple::DeviceEmbedding binding(unsigned slot, int tokens, int batch) {
        if (upload) return upload->binding(slot, tokens, batch);
        auto& probe = probe_slots.at(slot);
        auto bytes  = tokens * std::size_t(batch) * row.embedding_bytes();
        return {Tensor(probe.values.span().subspan(0, bytes), DType::BF16,
                       {dimension(row.embedding_elements()), tokens, batch}),
                probe.ready, probe.consumed};
    }
};

struct PleDriver::DevicePle {
    Resources& resources;
    const TextConfig& config;
    const DevicePleTable& table;
    CudaExecutionView consumer;
    CudaStream stream;
    CudaExecutionView producer;
    CudaCompletionEvent inputs, ready;
    ops::NgramHashParameters hash{};

    DevicePle(const execution::Parameters& p, Resources& r, DeviceContext& d,
              const DevicePleTable& t)
        : resources(r), config(p.profile->config.text), table(t), consumer(d.execution_view()),
          stream(d), producer(d.execution_view(stream.stream())), inputs(d), ready(d) {
        const auto& controls = p.model.definition().ple_parameters().hash;
        std::copy(controls.multipliers.begin(), controls.multipliers.end(),
                  hash.multipliers.begin());
        std::copy(controls.vocab_sizes.begin(), controls.vocab_sizes.end(),
                  hash.vocab_sizes.begin());
        std::copy(controls.offsets.begin(), controls.offsets.end(), hash.offsets.begin());
    }

    Tensor embedding(const execution::BatchView& batch) {
        return resources.packed(*resources.buffers().ple_embedding,
                                {dimension(config.ple->embedding), batch.tokens, batch.batch});
    }

    void lookup(const execution::BatchView& batch, ParallelExecution* parallel,
                const PackedInputLayout* layout, const ops::RaggedSequenceView* ragged) {
        auto output = embedding(batch);
        inputs.record(consumer.stream());
        inputs.wait(producer.stream());
        if (layout) {
            auto tail   = tails(resources.tensor(*layout->raw_tail),
                                resources.tensor(*layout->raw_tail_offsets));
            auto packed = output.view({output.ne[0], batch.tokens});
            ops::ngram_embedding_lookup(batch.ids, *ragged, {tail}, hash, config.eos, table.shards,
                                        packed, producer);
        } else {
            const auto& io = resources.buffers().batch;
            auto tail      = tails(resources.packed(*io.raw_tail, {2, batch.batch}),
                                   resources.tensor(*io.raw_tail_offsets).slice(0, 0, batch.batch));
            ops::ngram_embedding_lookup(batch.ids, batch.valid_columns, {tail}, hash, config.eos,
                                        table.shards, output, producer);
        }
        if (parallel) parallel->merge_unique(output, producer);
        ready.record(producer.stream());
    }
};

PleDriver::PleDriver(const execution::Parameters& p, Resources& r, DeviceContext& d) {
    const auto& table = p.model.ple_table();
    if (std::holds_alternative<std::monostate>(table)) return;
    if (const auto* t = std::get_if<DevicePleTable>(&table))
        mode_ = std::make_unique<DevicePle>(p, r, d, *t);
    else
        mode_ = std::make_unique<HostPle>(p, r.plan, d);
}

PleDriver::~PleDriver() = default;

PleDriver::HostPle* PleDriver::host() const {
    const auto* p = std::get_if<std::unique_ptr<HostPle>>(&mode_);
    return p ? p->get() : nullptr;
}

PleDriver::DevicePle* PleDriver::device() const {
    const auto* p = std::get_if<std::unique_ptr<DevicePle>>(&mode_);
    return p ? p->get() : nullptr;
}

bool PleDriver::requires_handoff() const noexcept { return host() != nullptr; }

bool PleDriver::require(std::optional<ple::Ticket>& ticket, runtime::ExecutionTicket owner,
                        std::span<const WorkRow> rows, std::uint32_t tokens, std::uint32_t batch,
                        bool proposal, std::span<const std::uint32_t> segments) {
    auto* h = host();
    if (!h) return true;
    const auto count = segments.empty() ? rows.size() : segments.size();
    auto inputs      = std::span(h->inputs).first(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& r = rows[segments.empty() ? i : segments[i]];
        inputs[i]     = {{r.member.sequence.value, r.member.sequence.generation, r.main_frontier,
                          r.ple_raw_tail.value()},
                         r.ids};
    }
    if (!segments.empty())
        ticket = h->pipeline->try_require_ragged(owner, tokens, inputs);
    else if (proposal)
        ticket = h->pipeline->try_begin(owner, tokens, batch, inputs);
    else
        ticket = h->pipeline->try_require(owner, tokens, batch, inputs);
    return ticket.has_value();
}

void PleDriver::lookup(const execution::BatchView& batch, ParallelExecution* parallel,
                       const PackedInputLayout* packed, const ops::RaggedSequenceView* ragged) {
    if (auto* d = device()) d->lookup(batch, parallel, packed, ragged);
}

const CudaCompletionEvent* PleDriver::collective_ready() const {
    auto* d = device();
    return d ? &d->ready : nullptr;
}

void PleDriver::wait_for_lookup(cudaStream_t stream) const {
    if (const auto* event = collective_ready()) event->wait(stream);
}

bool PleDriver::consume(std::optional<ple::Ticket> ticket, execution::TextRun* run,
                        const execution::BatchView& batch,
                        const std::function<void(std::uint32_t)>& launch_hook) {
    if (auto* h = host()) {
        const auto embedding = h->pipeline->try_consume(ticket.value());
        if (!embedding) return false;
        if (run) {
            embedding->ready.wait(h->cuda.stream());
            run->consume_ple(embedding->values);
            embedding->consumed.record(h->cuda.stream());
        } else
            launch_hook(ticket->slot);
        h->pipeline->consumer_submitted(*ticket);
    } else if (auto* d = device()) {
        d->ready.wait(d->consumer.stream());
        run->consume_ple(d->embedding(batch));
    }
    return true;
}

void PleDriver::prefetch(const PlePrefetch& next) {
    if (auto* h = host()) {
        const ple::InputRow row{{next.member.sequence.value, next.member.sequence.generation,
                                 next.frontier, next.raw_tail},
                                next.ids};
        h->pipeline->prefetch(next.ids.size(), {&row, 1});
    }
}

void PleDriver::append(std::optional<ple::Ticket> ticket, const Tensor& ids,
                       std::span<const std::uint32_t> extents, std::uint32_t step) {
    if (auto* h = host()) {
        h->pipeline->append_device(ticket.value(), ids, extents, step);
        h->pipeline->progress();
    }
}

void PleDriver::proposal_submitted(ple::Ticket ticket, std::span<const std::uint32_t> extents,
                                   std::uint32_t steps) {
    for (std::uint32_t step = 0; step < steps; ++step)
        host()->pipeline->append_submitted(ticket, extents, step);
}

void PleDriver::append_block(std::optional<ple::Ticket> ticket, const Tensor& ids,
                             std::span<const std::uint32_t> extents) {
    if (auto* h = host()) {
        h->pipeline->append_device_block(ticket.value(), ids, extents);
        h->pipeline->progress();
    }
}

void PleDriver::proposal_block_submitted(ple::Ticket ticket, std::span<const std::uint32_t> extents,
                                         std::uint32_t steps) {
    host()->pipeline->append_block_submitted(ticket, extents, steps);
}

void PleDriver::bind_proposal_block(ProposalCapture& capture, const Tensor& ids) {
    if (auto* h = host()) {
        capture.handoff_stream      = h->stream.stream();
        capture.steps.at(0).handoff = [h, ids](auto slot, auto cuda) {
            h->pipeline->capture_append_block(slot, ids, cuda);
        };
    }
}

void PleDriver::seal(std::optional<ple::Ticket> ticket, std::span<const std::uint32_t> extents) {
    if (auto* h = host()) {
        auto lengths = std::span(h->lengths).first(extents.size());
        std::ranges::transform(extents, lengths.begin(), [](auto n) { return n + 1; });
        h->pipeline->seal(ticket.value(), lengths);
    }
}

bool PleDriver::input_ready(std::optional<ple::Ticket> ticket,
                            const CudaCompletionEvent& copied) const {
    if (auto* h = host()) return ticket && h->pipeline->input_ready(*ticket);
    return copied.ready();
}

std::span<const TokenId> PleDriver::verify_input(std::optional<ple::Ticket> ticket,
                                                 std::uint32_t row, const TokenId* data, int width,
                                                 int count) const {
    if (auto* h = host()) return h->pipeline->input(ticket.value(), row);
    return {data + row * width, std::size_t(count)};
}

void PleDriver::bind_proposal(ProposalCapture& capture, std::function<Tensor(std::uint32_t)> ids) {
    if (auto* h = host()) {
        capture.handoff_stream = h->stream.stream();
        for (std::uint32_t step = 0; step < capture.steps.size(); ++step)
            capture.steps[step].handoff = [h, input = ids(step), step](auto slot, auto cuda) {
                h->pipeline->capture_append(slot, input, step, cuda);
            };
    }
}

void PleDriver::graph_handoff(execution::TextRun& run, const execution::BatchView& batch,
                              std::uint32_t slot, CudaExecutionView cuda) {
    const auto binding = host()->binding(slot, batch.tokens, batch.batch);
    binding.ready.wait_external(cuda.stream());
    run.consume_ple(binding.values);
    binding.consumed.record_external(cuda.stream());
}

void PleDriver::graph_consume(execution::TextRun& run, const execution::BatchView& batch) {
    if (auto* h = host()) {
        run.consume_ple(h->binding(0, batch.tokens, batch.batch).values);
    } else if (auto* d = device()) {
        d->ready.wait(d->consumer.stream());
        run.consume_ple(d->embedding(batch));
    }
}

void PleDriver::prepare_graph_inputs() {
    if (auto* h = host()) {
        for (unsigned slot = 0; slot < 2; ++slot) {
            const auto values = h->binding(slot, h->slot_capacity, 1).values;
            CUDA_CHECK(cudaMemsetAsync(values.data, 0, values.bytes(), h->cuda.stream()));
        }
    }
}

void PleDriver::progress() {
    if (auto* h = host()) h->pipeline->progress();
}

void PleDriver::cancel(runtime::ExecutionTicket t) {
    if (auto* h = host()) h->pipeline->cancel(t);
}

void PleDriver::cancel_sequence(std::uint64_t s) {
    if (auto* h = host()) h->pipeline->cancel_sequence(s);
}

bool PleDriver::retired(runtime::ExecutionTicket t) const {
    return !host() || host()->pipeline->retired(t);
}

void PleDriver::drain() {
    if (auto* h = host()) h->pipeline->drain();
    if (auto* d = device()) CUDA_CHECK(cudaStreamSynchronize(d->producer.stream()));
}

std::uint64_t PleDriver::uploaded_bytes() const {
    auto* h = host();
    return h && h->upload ? h->upload->uploaded_bytes() : 0;
}

std::optional<PleReadStats> PleDriver::stats() const {
    auto* h = host();
    if (!h || !h->prepare) return {};
    const auto s = h->prepare->stats();
    return PleReadStats{s.rows,  s.cache_hits, s.shared_rows,   s.shared_pages,
                        s.reads, s.read_bytes, uploaded_bytes()};
}
} // namespace ninfer::models::qwen4
