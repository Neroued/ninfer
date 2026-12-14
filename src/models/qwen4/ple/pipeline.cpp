#include "qwen4/ple/pipeline.h"

#include "ninfer/comm/collective.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/transfer.h"
#include "qwen4/ple/disk_table.h"
#include "qwen4/ple/host_table.h"
#include "qwen4/weights.h"

#include <algorithm>
#include <atomic>
#include <stdexcept>

namespace ninfer::models::qwen4::ple {
namespace {

enum class State { Idle, Appending, Preparing, Uploaded, Borrowed, Retiring, Failed };

struct Flight {
    std::uint32_t slot = 0, key = 0;
    // While unclaimed, key identifies the origin for cancellation only.
    std::optional<std::uint32_t> lookahead_offset;
    State state        = State::Idle;
    std::uint32_t rows = 0, tokens = 0, filled = 0;
    PinnedHostBuffer inputs;
    CompletionEvent produced, copied;
    bool copying = false;
    std::vector<TokenTail> tails;
    std::vector<std::uint32_t> offsets, valid;
    ExecutionView inline_upload_stream{};
    DeviceEmbeddingView view{};

    // The worker publishes output and error with done. The program never reuses
    // the input, output or cancellation bit until it has observed completion.
    std::atomic<bool> cancelled{false}, done{true};
    std::exception_ptr error;

    std::span<TokenId> ids() {
        return {reinterpret_cast<TokenId*>(inputs.data()), std::size_t{rows} * tokens};
    }

    TokenBatch batch() { return {ids(), tails, offsets, valid}; }
};

class PrepareService {
public:
    PrepareService(const HostTable& table, TokenId eos, std::uint32_t workers)
        : host_(std::in_place, table, eos, workers), serial_(std::in_place, table, eos, 1) {}

    PrepareService(DiskTable& table, TokenId eos) : disk_(&table), eos_(eos) {}

    [[nodiscard]] bool is_host() const noexcept { return host_.has_value(); }

    void decode_inline(Flight& f, std::span<std::uint16_t> output) noexcept {
        try {
            if (!f.cancelled.load(std::memory_order_relaxed)) {
                // A cancelled prediction can still own the team's error scratch.
                // Keep the small demand's inline graph upload order without waiting.
                if (last_job_ && last_job_->done.load(std::memory_order_acquire))
                    last_job_ = nullptr;
                auto& decoder = last_job_ ? *serial_ : *host_;
                decoder.decode(f.batch(), output, f.cancelled);
            }
        } catch (...) { f.error = std::current_exception(); }
        f.done.store(true, std::memory_order_release);
    }

    void submit(Flight& f, std::span<std::uint16_t> output) {
        TaskPool::Task task = [this, &f, output] {
            try {
                if (!f.cancelled.load(std::memory_order_relaxed)) {
                    if (host_)
                        host_->decode(f.batch(), output, f.cancelled);
                    else
                        disk_->decode(f.batch(), eos_, output, f.cancelled);
                }
            } catch (...) { f.error = std::current_exception(); }
            f.done.store(true, std::memory_order_release);
        };
        f.done.store(false, std::memory_order_relaxed);
        try {
            if (worker_.try_enqueue(task) != EnqueueResult::Accepted) {
                throw std::logic_error("PLE worker admission failed");
            }
        } catch (...) {
            f.done.store(true, std::memory_order_release);
            throw;
        }
        last_job_ = &f;
        f.state   = State::Preparing;
    }

    void drain() noexcept {
        worker_.shutdown();
        host_.reset();
        serial_.reset();
    }

private:
    Flight* last_job_ = nullptr; // Single FIFO worker, flights have stable addresses.
    std::optional<RowDecoder> host_, serial_;
    DiskTable* disk_ = nullptr;
    TokenId eos_     = 0;
    // A single dispatcher owns all DirectReadQueue operations. Host batches
    // fan out from this thread into RowDecoder's persistent worker team.
    TaskPool worker_{TaskPoolOptions{1, kUploadSlotCount, {}, {}}};
};

} // namespace

void run_device_ple_lookup_batched(const PleLayerWeights& weights,
                                   const ops::NgramHashParameters& hash, TokenId eos,
                                   comm::CollectiveGroup* ple_group, const Tensor& token_ids,
                                   const Tensor& valid_columns,
                                   const ops::PleTokenTailView& before, Tensor& embedding,
                                   const ExecutionView& exec) {
    if (weights.device_shards.empty()) {
        if (!ple_group) { throw std::invalid_argument("Qwen4 missing PLE table or embedding"); }
        zero_device_bytes_kernel_async(embedding.memory_span(), exec);
    } else {
        ops::ngram_embedding_lookup(token_ids, valid_columns, before, hash, eos,
                                    weights.device_shards, embedding, exec);
    }
    if (ple_group) {
        ple_group->enqueue({comm::Collective::AllReduce, embedding.dtype,
                            static_cast<std::size_t>(embedding.numel()), comm::Reduction::Sum},
                           embedding.const_memory_span(), embedding.memory_span(), &exec);
    }
}

void run_device_ple_lookup_ragged(const PleLayerWeights& weights,
                                  const ops::NgramHashParameters& hash, TokenId eos,
                                  comm::CollectiveGroup* ple_group, const Tensor& token_ids,
                                  const ops::RaggedBatchView& batch,
                                  const ops::PleTokenTailView& before, Tensor& embedding,
                                  const ExecutionView& exec) {
    if (weights.device_shards.empty()) {
        if (!ple_group) { throw std::invalid_argument("Qwen4 missing PLE table or embedding"); }
        zero_device_bytes_kernel_async(embedding.memory_span(), exec);
    } else {
        ops::ngram_embedding_lookup(token_ids, batch, before, hash, eos, weights.device_shards,
                                    embedding, exec);
    }
    if (ple_group) {
        ple_group->enqueue({comm::Collective::AllReduce, embedding.dtype,
                            static_cast<std::size_t>(embedding.numel()), comm::Reduction::Sum},
                           embedding.const_memory_span(), embedding.memory_span(), &exec);
    }
}

struct PleDriver::DeviceLookup {
    const PleLayerWeights& weights;
    ops::NgramHashParameters hash;
    TokenId eos;
    comm::CollectiveGroup* group;
};

struct PleDriver::Handoff {
    const DeviceContext& ctx;
    UploadSlots uploads;
    std::array<Flight, kUploadSlotCount> flights;
    PrepareService prepare;
    std::uint32_t next_slot_cursor = 0;
    bool drained                   = false;
    GpuStepFailure failure{};

    template <class Table, class... Args>
    Handoff(const DeviceContext& context, Table& table, TokenId eos, std::uint32_t max_tokens,
            Args... args)
        : ctx(context), uploads(ctx, max_tokens, table.parameters()), prepare(table, eos, args...) {
        for (std::uint32_t i = 0; i < flights.size(); ++i) {
            auto& f    = flights[i];
            f.slot     = i;
            f.inputs   = PinnedHostBuffer(std::size_t{max_tokens} * sizeof(TokenId));
            f.produced = CompletionEvent(ctx);
            f.copied   = CompletionEvent(ctx);
        }
    }

    Flight* find(std::uint32_t key) noexcept {
        for (auto& f : flights)
            if (f.state != State::Idle && !f.lookahead_offset && f.key == key) return &f;
        return nullptr;
    }

    Flight* lookahead() noexcept {
        for (auto& f : flights)
            if (f.lookahead_offset && f.state != State::Retiring) return &f;
        return nullptr;
    }

    Flight* begin(std::uint32_t key, std::uint32_t rows, std::uint32_t tokens,
                  std::span<const TokenTail> tails, std::span<const std::uint32_t> offsets,
                  std::span<const std::uint32_t> valid,
                  std::optional<std::uint32_t> lookahead_offset = {}) {
        if (drained) throw std::logic_error("PLE driver already drained");
        if (!lookahead_offset && find(key)) return nullptr;
        if (auto* prediction = lookahead()) {
            if (lookahead_offset) return nullptr;
            cancel(*prediction);
        }
        for (std::size_t off = 0; off < flights.size(); ++off) {
            const std::size_t idx = (next_slot_cursor + off) % flights.size();
            auto& f               = flights[idx];
            // Synchronous Host decode can bypass progress() between submissions.
            if (f.lookahead_offset && f.state == State::Retiring) retire(f, false);
            if (f.state != State::Idle) continue;
            if (!rows || !tokens || std::size_t{rows} * tokens > f.inputs.size() / sizeof(TokenId))
                throw std::out_of_range("PLE input exceeds slot capacity");
            f.rows   = rows;
            f.tokens = tokens;
            f.tails.assign(tails.begin(), tails.end());
            f.offsets.assign(offsets.begin(), offsets.end());
            f.valid.assign(valid.begin(), valid.end());
            f.batch().validate();
            f.key              = key;
            f.lookahead_offset = lookahead_offset;
            f.cancelled.store(false, std::memory_order_relaxed);
            f.error                = nullptr;
            f.inline_upload_stream = {};
            f.state                = State::Appending;
            next_slot_cursor = static_cast<std::uint32_t>((idx + 1U) % flights.size());
            return &f;
        }
        return nullptr;
    }

    void submit(Flight& f, ExecutionView inline_upload_stream = {}) {
        // Small Host RAM batches (MTP0 B<=64, DFlash2 B=1..8) decode in ~4-50 us in RAM;
        // running inline avoids double TaskPool wakeup and poll-loop bubbles.
        constexpr std::size_t kInlineHostMaxTokens = 64U;
        if (prepare.is_host() && !f.lookahead_offset && f.ids().size() <= kInlineHostMaxTokens) {
            prepare.decode_inline(f, uploads.host_output(f.slot, f.ids().size()));
            if (f.error) {
                f.state = State::Failed;
                return;
            }
            try {
                f.view = inline_upload_stream.valid()
                             ? uploads.upload_on_stream(f.slot, f.tokens, f.rows,
                                                        inline_upload_stream)
                             : uploads.upload(f.slot, f.tokens, f.rows);
                f.state = State::Uploaded;
            } catch (...) {
                fail_transfer(f);
            }
            return;
        }
        prepare.submit(f, uploads.host_output(f.slot, f.ids().size()));
    }

    // A slot has three possible owners: the decoder, transfer and the final
    // reader. Only this transition returns both halves of a flight to the pool.
    void retire(Flight& f, bool blocking) noexcept {
        if (!f.done.load(std::memory_order_acquire)) return;
        try {
            if (f.copying) {
                if (blocking) f.copied.synchronize();
                else if (!f.copied.ready()) return;
            }
            if (!uploads.release(f.slot, blocking)) return;
        } catch (...) {
            if (!failure) failure = {f.key, std::current_exception()};
            return;
        }
        f.copying              = false;
        f.error                = nullptr;
        f.inline_upload_stream = {};
        f.view                 = {};
        f.lookahead_offset.reset();
        f.state                = State::Idle;
    }

    void advance_noexcept(Flight& f) noexcept {
        if (f.state == State::Retiring) return retire(f, false);
        if (f.state != State::Appending && f.state != State::Preparing) return;
        try {
            if (f.copying) {
                if (!f.copied.ready()) return;
                f.copying = false;
            }
            if (f.state == State::Appending && f.filled == f.tokens)
                submit(f, f.inline_upload_stream);
            if (!f.done.load(std::memory_order_acquire)) return;
            if (f.state == State::Preparing) {
                if (f.error) {
                    f.state = State::Failed;
                    return;
                }
                f.view  = uploads.upload(f.slot, f.tokens, f.rows);
                f.state = State::Uploaded;
            }
        } catch (...) {
            fail_transfer(f);
        }
    }

    // A copy may have been submitted before its event failed to record.
    void fail_transfer(Flight& f) noexcept {
        f.error = std::current_exception();
        f.state = State::Failed;
        try {
            ctx.synchronize(StreamDomain::Transfer);
            f.copying = false;
        } catch (...) {
            if (!failure) failure = {f.key, f.error};
        }
    }

    void cancel(Flight& f) noexcept {
        if (f.state == State::Idle) return;
        f.cancelled.store(true, std::memory_order_relaxed);
        if (f.state == State::Borrowed ||
            (f.state == State::Uploaded && f.view.ready_event == nullptr)) {
            try {
                uploads.mark_consumed(f.slot, ctx.compute_view());
            } catch (...) {
                if (!failure) failure = {f.key, std::current_exception()};
                return;
            }
        }
        f.state = State::Retiring;
        retire(f, false);
    }

    void drain() noexcept {
        if (drained) return;
        for (auto& f : flights) cancel(f);
        prepare.drain();
        for (auto& f : flights) {
            if (f.state == State::Retiring) retire(f, true);
        }
        drained = true;
    }
};

PleDriver::PleDriver() = default;

PleDriver::PleDriver(const PleLayerWeights& weights, const LookupParameters& params, TokenId eos,
                     const PleDeviceShardAssignment& assignment, comm::CollectiveGroup* group) {
    if (!assignment.owns_ple_layer || assignment.shard_begin > assignment.shard_end ||
        assignment.shard_end > params.shards.size() ||
        weights.device_shards.size() != assignment.local_shard_count() ||
        (!assignment.needs_all_reduce() && weights.device_shards.size() != params.shards.size()))
        throw std::invalid_argument("PLE device weights do not match shard assignment");
    if (assignment.needs_all_reduce() && (!group || group->size() != assignment.group_size ||
                                          group->rank() != assignment.group_rank))
        throw std::invalid_argument("missing or inconsistent PLE device group");
    device_ = std::make_unique<DeviceLookup>(weights, params.hash.to_ops(), eos,
                                             assignment.needs_all_reduce() ? group : nullptr);
}

PleDriver::PleDriver(const DeviceContext& ctx, const HostTable& table, TokenId eos,
                     std::uint32_t max_tokens, std::uint32_t workers)
    : handoff_(std::make_unique<Handoff>(ctx, table, eos, max_tokens, workers)) {}

PleDriver::PleDriver(const DeviceContext& ctx, DiskTable& table, TokenId eos,
                     std::uint32_t max_tokens)
    : handoff_(std::make_unique<Handoff>(ctx, table, eos, max_tokens)) {}

PleDriver::~PleDriver() { drain(); }

const GpuStepFailure& PleDriver::unrecoverable_error() const noexcept {
    static const GpuStepFailure none{};
    return handoff_ ? handoff_->failure : none;
}

bool PleDriver::requires_handoff() const noexcept { return handoff_ != nullptr; }

bool PleDriver::is_host_ram() const noexcept {
    return handoff_ != nullptr && handoff_->prepare.is_host();
}

void PleDriver::run_device_lookup_batched(const Tensor& ids, const Tensor& valid,
                                          const ops::PleTokenTailView& before, Tensor& embedding,
                                          const ExecutionView& exec) const {
    if (!device_) throw std::logic_error("PLE device lookup is inactive");
    run_device_ple_lookup_batched(device_->weights, device_->hash, device_->eos, device_->group,
                                  ids, valid, before, embedding, exec);
}

void PleDriver::run_device_lookup_ragged(const Tensor& ids, const ops::RaggedBatchView& batch,
                                         const ops::PleTokenTailView& before, Tensor& embedding,
                                         const ExecutionView& exec) const {
    if (!device_) throw std::logic_error("PLE device lookup is inactive");
    run_device_ple_lookup_ragged(device_->weights, device_->hash, device_->eos, device_->group, ids,
                                 batch, before, embedding, exec);
}

bool PleDriver::begin_batched(std::uint32_t key, std::uint32_t rows, std::uint32_t tokens,
                              std::span<const TokenTail> tails, std::span<const TokenId> initial,
                              bool append, std::span<const std::uint32_t> valid,
                              ExecutionView inline_upload_stream) {
    if (!handoff_) throw std::logic_error("PLE handoff is inactive");
    if (!rows || rows != tails.size() || initial.size() % rows || initial.size() / rows > tokens ||
        append != (initial.size() / rows < tokens))
        throw std::invalid_argument("invalid PLE batched prefix");
    auto* f = handoff_->begin(key, rows, tokens, tails, {}, valid);
    if (!f) return false;
    f->inline_upload_stream = inline_upload_stream;
    f->filled               = static_cast<std::uint32_t>(initial.size() / rows);
    if (!append) {
        std::ranges::copy(initial, f->ids().begin());
        handoff_->submit(*f, f->inline_upload_stream);
    } else if (f->filled) {
        for (std::size_t b = 0; b < rows; ++b)
            std::copy_n(initial.data() + b * f->filled, f->filled, f->ids().data() + b * tokens);
    }
    return true;
}

bool PleDriver::begin_ragged(std::uint32_t key, std::uint32_t total,
                             std::span<const std::uint32_t> offsets,
                             std::span<const TokenTail> tails, std::span<const TokenId> ids) {
    if (!handoff_) throw std::logic_error("PLE handoff is inactive");
    if (ids.size() != total || offsets.empty())
        throw std::invalid_argument("invalid PLE ragged batch");
    auto* f = handoff_->begin(key, 1, total, tails, offsets, {});
    if (!f) return false;
    f->filled = total;
    std::ranges::copy(ids, f->ids().begin());
    handoff_->submit(*f);
    return true;
}

bool PleDriver::prefetch(std::uint32_t origin, const model::PleLookaheadRange& hint) {
    if (!handoff_ || !hint.token_count) return false;
    const std::span<const TokenId> ids = hint.ple_token_ids;
    const TokenTail tail{ids[0], ids[1]};
    auto* f = handoff_->begin(origin, 1, hint.token_count, {&tail, 1}, {}, {}, hint.token_offset);
    if (!f) return false;
    f->filled = hint.token_count;
    std::ranges::copy(ids.subspan(2, hint.token_count), f->ids().begin());
    handoff_->submit(*f);
    return true;
}

bool PleDriver::try_claim(std::uint32_t key, const model::SequenceStepWork& row) {
    auto* f = handoff_ ? handoff_->lookahead() : nullptr;
    if (!f) return false;
    if (row.kind != model::SequenceWorkKind::Prefill || row.token_offset != *f->lookahead_offset ||
        row.token_count != f->tokens || !std::ranges::equal(row.ple_token_ids, f->tails.front()) ||
        !std::ranges::equal(row.input_tokens, f->ids())) {
        handoff_->cancel(*f);
        return false;
    }
    if (handoff_->find(key)) return false;
    f->key = key;
    f->lookahead_offset.reset();
    return true;
}

void PleDriver::append_device_tokens(std::uint32_t key, const Tensor& ids, std::uint32_t count,
                                     ExecutionView compute) {
    auto* f = handoff_ ? handoff_->find(key) : nullptr;
    if (!f || f->state != State::Appending) throw std::logic_error("no open PLE append");
    if (!count || count > f->tokens - f->filled)
        throw std::invalid_argument("invalid PLE append length");
    const auto width = count * sizeof(TokenId);
    // Single-column vectors are dense. Slices of [tokens, rows] retain the parent pitch.
    const auto pitch = ids.ne[1] == 1 ? width : static_cast<std::size_t>(ids.nb[1]);
    const ConstMemorySpan source{static_cast<const std::byte*>(ids.data),
                                 pitch * (f->rows - 1) + width, ids.memory_kind, ids.device_id};
    const auto offset = f->filled * sizeof(TokenId);
    const auto dst    = f->inputs.span().subspan(offset, f->inputs.size() - offset);
    // Small D2H on compute stream avoids cross-stream EventRecord/StreamWaitEvent WDDM latency
    // (~35 us) so CPU wakes immediately after Proposal finishes while Prefix runs.
    try {
        if (f->rows == 1U) {
            copy_bytes_async(dst.subspan(0, width), source.subspan(0, width), compute);
        } else {
            copy_rows_async(dst, f->tokens * sizeof(TokenId), source, pitch, width, f->rows,
                            compute);
        }
        f->copied.record(compute);
    } catch (...) {
        handoff_->fail_transfer(*f);
        throw;
    }
    f->copying = true;
    f->filled += count;
}

void PleDriver::progress() noexcept {
    if (handoff_)
        for (auto& f : handoff_->flights) handoff_->advance_noexcept(f);
}

std::optional<DeviceEmbeddingView> PleDriver::try_consume(std::uint32_t key) {
    auto* f = handoff_ ? handoff_->find(key) : nullptr;
    if (!f) return std::nullopt;
    handoff_->advance_noexcept(*f);
    if (f->state == State::Failed) {
        const auto err = f->error;
        handoff_->cancel(*f);
        std::rethrow_exception(err);
    }
    if (f->state != State::Uploaded) return std::nullopt;
    f->state = State::Borrowed;
    return f->view;
}

void PleDriver::mark_consumed(std::uint32_t key, ExecutionView compute) {
    auto* f = handoff_ ? handoff_->find(key) : nullptr;
    if (!f || f->state != State::Borrowed) throw std::logic_error("no borrowed PLE embedding");
    handoff_->uploads.mark_consumed(f->slot, compute);
    f->state = State::Retiring;
    // Submit the predicted upload during the suffix if preparation has finished.
    if (auto* next = handoff_->lookahead()) handoff_->advance_noexcept(*next);
}

void PleDriver::mark_consumed_external(std::uint32_t key) {
    auto* f = handoff_ ? handoff_->find(key) : nullptr;
    if (!f || f->state != State::Borrowed) throw std::logic_error("no borrowed PLE embedding");
    handoff_->uploads.mark_consumed_external(f->slot);
    f->state = State::Retiring;
}

void PleDriver::cancel(std::uint32_t key) noexcept {
    if (!handoff_) return;
    for (auto& f : handoff_->flights)
        if (f.key == key) handoff_->cancel(f);
}

void PleDriver::cancel_all() noexcept {
    if (!handoff_) return;
    for (auto& f : handoff_->flights) handoff_->cancel(f);
}

bool PleDriver::is_retired(std::uint32_t key) const noexcept {
    if (!handoff_) return true;
    auto* f = handoff_->find(key);
    if (!f) return true;
    if (f->state == State::Retiring) { handoff_->advance_noexcept(*f); }
    return f->state == State::Idle;
}

void PleDriver::drain() noexcept {
    if (handoff_) handoff_->drain();
}

} // namespace ninfer::models::qwen4::ple
