#include "ninfer/eplb/transfer_channel.h"

#include "eplb/slot_pack_kernels.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/transfer.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ninfer::eplb {
namespace {
using Status                   = TransferJobStatus;
using Blob                     = std::vector<std::byte>;
using Clock                    = std::chrono::steady_clock;
constexpr auto kDevice         = context::StorageTier::Device;
constexpr std::size_t kWord    = sizeof(std::uint64_t);
constexpr std::size_t kControl = 64;

// The bootstrap exchange is an all-gather. Each rank publishes one length-delimited
// mailbox per destination because RDMA offers and answers contain pair-specific QPs.
template <class Make>
std::vector<Blob> exchange(const TransferChannelConfig& cfg, Make make) {
    Blob local;
    for (std::uint32_t peer = 0; peer < cfg.ep_size; ++peer) {
        const auto data = peer == cfg.ep_rank ? Blob{} : make(peer);
        const auto n    = static_cast<std::uint32_t>(data.size());
        const auto pos  = local.size();
        local.resize(pos + sizeof(n) + n);
        std::memcpy(local.data() + pos, &n, sizeof(n));
        if (n) std::memcpy(local.data() + pos + sizeof(n), data.data(), n);
    }
    const auto all =
        cfg.endpoint_exchange(cfg.transfer_group_id, cfg.ep_size, cfg.ep_rank, local, 120000);
    if (all.size() != cfg.ep_size) throw std::runtime_error("EPLB endpoint count mismatch");
    std::vector<Blob> result(cfg.ep_size);
    for (std::uint32_t peer = 0; peer < cfg.ep_size; ++peer) {
        if (peer == cfg.ep_rank) continue;
        std::span<const std::byte> bytes(all[peer]);
        for (std::uint32_t i = 0; i <= cfg.ep_rank; ++i) {
            std::uint32_t n{};
            if (bytes.size() < sizeof(n)) throw std::runtime_error("truncated EPLB mailbox");
            std::memcpy(&n, bytes.data(), sizeof(n));
            bytes = bytes.subspan(sizeof(n));
            if (bytes.size() < n) throw std::runtime_error("truncated EPLB endpoint");
            if (i == cfg.ep_rank) result[peer].assign(bytes.begin(), bytes.begin() + n);
            bytes = bytes.subspan(n);
        }
    }
    return result;
}

struct Round {
    std::uint32_t peer;
    std::uint64_t ready;
    std::uint32_t send        = kInvalidSlot;
    std::uint32_t receive     = kInvalidSlot;
    std::size_t rx            = 0;
    std::size_t staged_source = 0;
    bool live                 = false;
};

struct Schedule {
    std::vector<Round> rounds;
    // Live destinations must stay untouched until the global commit directive.
    std::map<std::uint32_t, std::size_t> pending;
};

// Place each move after the last use of either rank. Independent pairs run in
// parallel, with only pairwise dependencies and no EP-wide host barriers.
Schedule schedule(const EplbMigrationPlan& plan, const TransferChannelConfig& cfg,
                  const ExpertSlotPayload& payload, std::size_t stride, std::uint64_t epoch) {
    Schedule out;
    std::vector<std::uint32_t> last(cfg.ep_size);
    std::vector<std::uint32_t> retained(cfg.ep_size);
    const auto me         = cfg.ep_rank;
    const auto check_slot = [&](std::uint32_t rank, std::uint32_t slot) {
        if (rank >= cfg.ep_size || (rank == me && slot >= payload.slot_count))
            throw std::invalid_argument("EPLB move outside peer or slot domain");
    };
    for (const auto& m : plan.moves) {
        check_slot(m.rank_b, m.slot_b);
        if (m.kind == EplbMoveKind::EvictReplica) continue;
        check_slot(m.rank_a, m.slot_a);
        const bool swap = m.kind == EplbMoveKind::SwapPrimary;
        if (!swap && m.kind != EplbMoveKind::Replicate)
            throw std::invalid_argument("unknown EPLB migration kind");
        const bool replaces = std::any_of(plan.moves.begin(), plan.moves.end(), [&](const auto& e) {
            return e.kind == EplbMoveKind::EvictReplica && e.rank_b == m.rank_b &&
                   e.slot_b == m.slot_b;
        });
        const auto seq      = std::max(last[m.rank_a], last[m.rank_b]) + 1;
        last[m.rank_a] = last[m.rank_b] = seq;
        const auto ready                = epoch + 2ULL * seq;
        const auto add = [&](std::uint32_t rank, std::uint32_t peer, std::uint32_t send,
                             std::uint32_t receive, bool live) {
            const auto rx = retained[rank] + 1;
            if (receive != kInvalidSlot && rx > cfg.max_rx_slots)
                throw std::invalid_argument("EPLB plan exceeds RX staging before atomic commit");
            if (live) ++retained[rank];
            if (rank != me) return;
            Round r{peer, ready, send, receive, stride * rx, 0, live};
            if (const auto it = out.pending.find(send); it != out.pending.end())
                r.staged_source = it->second;
            out.rounds.push_back(r);
        };
        if (m.rank_a == m.rank_b) {
            add(m.rank_a, m.rank_b, m.slot_a, m.slot_b, swap || replaces);
            if (swap) add(m.rank_b, m.rank_a, m.slot_b, m.slot_a, true);
        } else {
            add(m.rank_a, m.rank_b, m.slot_a, swap ? m.slot_a : kInvalidSlot, swap);
            add(m.rank_b, m.rank_a, swap ? m.slot_b : kInvalidSlot, m.slot_b, swap || replaces);
        }
        // Both directions of a local swap read the pre-swap mapping. Later moves
        // (e.g. replication of a just-swapped primary) use the new staged packet.
        for (auto it = out.rounds.rbegin(); it != out.rounds.rend() && it->ready == ready; ++it)
            if (it->live) out.pending[it->receive] = it->rx;
    }
    return out;
}

std::size_t slot_stride(const TransferChannelConfig& cfg, const DeviceContext& ctx) {
    if (!cfg.ep_size || cfg.ep_rank >= cfg.ep_size || !cfg.max_slot_bytes ||
        !cfg.step_chunk_bytes || cfg.max_rx_slots < 2 || cfg.device_id != ctx.device_id() ||
        (cfg.ep_size > 1 && !cfg.endpoint_exchange) ||
        (!cfg.ep_peer_global_ranks.empty() && cfg.ep_peer_global_ranks.size() != cfg.ep_size) ||
        (!cfg.ep_peer_localities.empty() && cfg.ep_peer_localities.size() != cfg.ep_size) ||
        cfg.max_slot_bytes > (SIZE_MAX - kControl) / (1ULL + cfg.max_rx_slots) - 255)
        throw std::invalid_argument("invalid EPLB transfer channel configuration");
    return (cfg.max_slot_bytes + 255) & ~std::size_t{255};
}

class Channel final : public ExpertTransferChannel {
public:
    Channel(const TransferChannelConfig& cfg, DeviceContext& ctx)
        : cfg_(cfg), exec_(ctx.transfer_view()), stride_(slot_stride(cfg, ctx)),
          control_(stride_ * (1ULL + cfg.max_rx_slots)), arena_(cfg.device_id, control_ + kControl),
          signals_(2 * kWord), fence_(ctx), compute_done_(ctx),
          cross_node_(!cfg.all_peers_same_node) {
        if (cfg.ep_size == 1) return;
        for (std::uint32_t i = 0; i < cfg.ep_size; ++i) {
            const auto global = cfg.ep_peer_global_ranks.empty() ? i : cfg.ep_peer_global_ranks[i];
            peers_.push_back({1ULL + global, 1ULL + cfg.transfer_group_id, global});
            if (!cfg.ep_peer_localities.empty())
                cross_node_ |= cfg.ep_peer_localities[i].node_id !=
                               cfg.ep_peer_localities[cfg.ep_rank].node_id;
        }
        fill_bytes_async(arena_.span(), 0, exec_);
        warmup_slot_pack_kernels(exec_);
        fence_.record(exec_);
        model::PdTransferConfig pd;
        pd.enabled                     = true;
        pd.staging_ring_mb             = 16;
        pd.max_concurrent_staged_lanes = 2;
        pd.max_inflight_ipc_transfers  = 2;
        hub_                           = std::make_unique<comm::PdTransferHub>(pd);
        // Auto registration admits direct IPC on the same host and omits declined
        // GDR MRs (including UMA EFAULT) before offering staged RDMA and TCP.
        hub_->register_arenas(arena_.span(), {}, {stride_, control_});
        fence_.synchronize();
        const auto& me    = peers_[cfg.ep_rank];
        const auto offers = exchange(
            cfg, [&](auto peer) { return hub_->prepare_connect_offer(me, peers_[peer], kDevice); });
        const auto answers = exchange(cfg, [&](auto peer) {
            return hub_->accept_peer(me, peers_[peer], kDevice, offers[peer]);
        });
        for (std::uint32_t i = 0; i < cfg.ep_size; ++i)
            if (i != cfg.ep_rank) hub_->connect_peer(me, peers_[i], kDevice, answers[i]);
    }

    ~Channel() override { quiesce_imports(); }

    void quiesce_imports() noexcept override {
        if (quiesced_) return;
        quiesced_ = true;
        try {
            if (ticket_) {
                hub_->abort_ticket(*ticket_);
                ticket_.reset();
            }
            status_ = Status::Idle;
            job_    = {};
            if (hub_) {
                const auto deadline = Clock::now() + std::chrono::seconds(3);
                for (std::size_t i = 0; i < peers_.size(); ++i)
                    if (i != cfg_.ep_rank) hub_->disconnect_peer(peers_[i], deadline);
            }
            fence_.record(exec_);
            fence_.synchronize();
        } catch (...) {}
    }

    void register_layer(std::uint32_t id, const ExpertSlotPayload& payload) override {
        if (!payload.valid() || payload.device_id != cfg_.device_id ||
            payload.slot_bytes > cfg_.max_slot_bytes)
            throw std::invalid_argument("invalid EPLB slot payload");
        std::size_t bytes = 0;
        for (const auto& p : std::span(payload.planes).first(payload.plane_count)) {
            if (!p.base || !p.exact_bytes || p.slot_stride < p.exact_bytes ||
                p.device_id != payload.device_id || p.memory_kind != MemoryKind::Device ||
                p.exact_bytes > payload.slot_bytes - bytes)
                throw std::invalid_argument("invalid EPLB slot plane");
            bytes += p.exact_bytes;
        }
        if (bytes != payload.slot_bytes || !layers_.emplace(id, payload).second)
            throw std::invalid_argument("inconsistent EPLB packet size or duplicate layer");
    }

    bool submit_plan(const EplbMigrationPlan& plan) override {
        if (quiesced_ || status_ != Status::Idle) return false;
        if (!plan.plan_id || plan.empty() || !layers_.contains(plan.layer_id) || poisoned_) {
            error_ =
                poisoned_ ? "EPLB transport did not retire remote access" : "invalid EPLB plan";
            return false;
        }
        error_.clear();
        payload_ = &layers_.at(plan.layer_id);
        epoch_ += 1ULL << 32;
        try {
            job_ = schedule(plan, cfg_, *payload_, stride_, epoch_);
        } catch (const std::invalid_argument& e) {
            error_ = e.what();
            return false;
        }
        id_     = plan.plan_id;
        index_  = 0;
        state_  = State::Start;
        status_ = job_.rounds.empty() ? Status::Ready : Status::InProgress;
        if (status_ == Status::InProgress) progress(false);
        return true;
    }

    void step_budget_advance() override {
        if (status_ == Status::InProgress || cancelled_) progress(true);
    }

    Status poll_status(std::uint64_t id) override {
        if (id != id_) return Status::Idle;
        if (status_ == Status::InProgress || cancelled_) progress(false);
        return status_;
    }

    void wait_unpack_on_compute(std::uint64_t id, const ExecutionView& compute) override {
        if (id != id_ || status_ != Status::Ready)
            throw std::logic_error("EPLB plan is not ready for commit");
        if (!job_.pending.empty()) {
            // The previous step can still be reading live slots. Cross both stream
            // boundaries on device, then let the caller publish its new routing map.
            compute_done_.record(compute);
            compute_done_.wait(exec_);
            for (auto [slot, offset] : job_.pending)
                unpack_expert_slot_async(arena_.data() + offset, *payload_, slot, exec_);
            fence_.record(exec_);
        }
        if (!job_.rounds.empty()) fence_.wait(compute);
        status_ = Status::Idle;
    }

    void abort_plan(std::uint64_t id) override {
        if (id != id_ || status_ == Status::Idle) return;
        // Abort is best effort for DMA backends. Retire our outstanding read before
        // advertising cancellation. The next pack also waits out a previous TX reader.
        if (ticket_) hub_->abort_ticket(*ticket_);
        fence_.record(exec_);
        cancelled_ = epoch_ + UINT32_MAX;
        job_       = {};
        status_    = Status::Idle;
        progress(false);
    }

    bool has_cross_node_peers() const noexcept override { return cross_node_; }

    std::size_t staging_device_bytes() const noexcept override { return arena_.size(); }

    std::string last_error() const override { return error_; }

private:
    enum class State { Start, Ready, Signal, Copy, Finish, Done, Next };

    struct Reader {
        std::uint32_t peer;
        std::uint64_t done;
    };

    void publish(std::uint64_t value) {
        std::memcpy(signals_.data(), &value, kWord);
        copy_bytes_async(arena_.span().subspan(control_, kWord), signals_.span().subspan(0, kWord),
                         exec_);
    }

    void submit_read(std::uint32_t peer, comm::TransferOp op) {
        ticket_ = hub_->submit_batch(peers_[peer], kDevice, comm::TransferDirection::ReadFromRemote,
                                     std::span(&op, 1), {}, exec_.native_stream());
        requested_ = op.bytes;
    }

    bool retired(bool cancelling = false) {
        if (!ticket_) return true;
        std::vector<comm::CompletedTransfer> completed;
        hub_->poll_completions(completed);
        if (completed.empty()) return false;
        const auto& c = completed.front();
        if (c.ticket != *ticket_) throw std::logic_error("unexpected EPLB ticket");
        ticket_.reset();
        poisoned_ |= !c.remote_retired;
        if (!cancelling && (!c.ok || poisoned_ || c.bytes != requested_))
            throw std::runtime_error(c.error.empty() ? "incomplete EPLB transfer" : c.error);
        return true;
    }

    // Pull a peer's monotonic ready/done word through the negotiated transport.
    // A greater round proves the peer has already finished all earlier local uses.
    void probe(Reader expected, State next) {
        expected_     = expected;
        after_signal_ = next;
        submit_read(expected.peer, {control_, control_ + kWord, kWord});
        state_ = State::Signal;
    }

    void progress(bool budget) {
        try {
            // Some backends cannot retract a submitted DMA. Carry its retirement
            // across an abort without stalling the step host or reusing the arena.
            if (cancelled_) {
                if (!retired(true) || !fence_.ready()) return;
                if (hub_ && !poisoned_) {
                    publish(cancelled_);
                    fence_.record(exec_);
                }
                cancelled_ = 0;
            }
            if (status_ != Status::InProgress) return;
            if (poisoned_) throw std::runtime_error("EPLB peer access did not retire");
            if (!retired() || !fence_.ready()) return;
            const auto& r    = job_.rounds[index_];
            const bool local = r.peer == cfg_.ep_rank;
            auto arena       = arena_.span();
            switch (state_) {
            case State::Start:
                if (reader_) {
                    probe(*reader_, State::Start);
                    return;
                }
                offset_ = 0;
                if (r.send != kInvalidSlot) {
                    if (r.staged_source)
                        copy_bytes_async(arena.subspan(0, payload_->slot_bytes),
                                         arena.subspan(r.staged_source, payload_->slot_bytes),
                                         exec_);
                    else
                        pack_expert_slot_async(*payload_, r.send, arena.data, exec_);
                    if (!local) {
                        reader_ = Reader{r.peer, r.ready + 1};
                        publish(r.ready);
                    }
                    fence_.record(exec_);
                }
                state_ = State::Ready;
                return;
            case State::Ready:
                if (r.receive == kInvalidSlot) {
                    probe(*reader_, State::Next);
                    return;
                }
                if (!local) {
                    probe({r.peer, r.ready}, State::Copy);
                    return;
                }
                state_ = State::Copy;
                break;
            case State::Signal:
                copy_bytes_async(signals_.span().subspan(kWord, kWord),
                                 arena.subspan(control_ + kWord, kWord), exec_);
                fence_.record(exec_);
                state_ = State::Done;
                return;
            case State::Done: {
                std::uint64_t word{};
                std::memcpy(&word, signals_.data() + kWord, kWord);
                if (word < expected_.done) {
                    probe(expected_, after_signal_);
                    return;
                }
                if (after_signal_ == State::Copy &&
                    (word >> 32 != epoch_ >> 32 || static_cast<std::uint32_t>(word) == UINT32_MAX))
                    throw std::runtime_error("EPLB peer aborted before transfer");
                if (after_signal_ != State::Copy) reader_.reset();
                state_ = after_signal_;
                return;
            }
            case State::Copy:
                break;
            case State::Finish:
                if (!r.live)
                    unpack_expert_slot_async(arena.data + r.rx, *payload_, r.receive, exec_);
                if (!local) publish(r.ready + 1);
                fence_.record(exec_);
                state_ = State::Next;
                return;
            case State::Next:
                if (reader_) {
                    probe(*reader_, State::Next);
                    return;
                }
                if (++index_ == job_.rounds.size())
                    status_ = Status::Ready;
                else
                    state_ = State::Start;
                return;
            }
            if (!budget) return;
            const auto bytes = std::min(cfg_.step_chunk_bytes, payload_->slot_bytes - offset_);
            if (local) {
                copy_bytes_async(arena.subspan(r.rx + offset_, bytes),
                                 arena.subspan(offset_, bytes), exec_);
                fence_.record(exec_);
            } else {
                submit_read(r.peer, {offset_, r.rx + offset_, bytes});
            }
            offset_ += bytes;
            if (offset_ == payload_->slot_bytes) state_ = State::Finish;
        } catch (const std::exception& e) {
            error_  = e.what();
            status_ = Status::Failed;
        }
    }

    TransferChannelConfig cfg_;
    ExecutionView exec_;
    std::size_t stride_, control_;
    DeviceBuffer arena_;
    PinnedHostBuffer signals_;
    CompletionEvent fence_, compute_done_;
    bool cross_node_;
    std::vector<comm::TransferPeerKey> peers_;
    std::unique_ptr<comm::PdTransferHub> hub_;
    std::map<std::uint32_t, ExpertSlotPayload> layers_;
    const ExpertSlotPayload* payload_ = nullptr;
    Schedule job_;
    std::uint64_t id_ = 0, epoch_ = 0, cancelled_ = 0;
    std::size_t index_ = 0, offset_ = 0, requested_ = 0;
    Status status_ = Status::Idle;
    State state_ = State::Start, after_signal_ = State::Start;
    Reader expected_{};
    std::optional<Reader> reader_;
    std::optional<comm::TransferTicket> ticket_;
    bool poisoned_ = false;
    bool quiesced_ = false;
    std::string error_;
};
} // namespace

std::unique_ptr<ExpertTransferChannel>
make_expert_transfer_channel(const TransferChannelConfig& config, DeviceContext& device_ctx) {
    return std::make_unique<Channel>(config, device_ctx);
}
} // namespace ninfer::eplb
