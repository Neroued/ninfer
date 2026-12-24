#include "ninfer/distributed/mux_control_transport.h"

#include <sys/eventfd.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ninfer::distributed {
namespace {

std::uint32_t read_u32_le(const std::byte* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

std::uint64_t read_u64_le(const std::byte* p) noexcept {
    return static_cast<std::uint64_t>(read_u32_le(p)) |
           (static_cast<std::uint64_t>(read_u32_le(p + 4)) << 32);
}

void append_u32(std::vector<std::byte>& out, std::uint32_t v) {
    out.push_back(static_cast<std::byte>(v & 0xFFU));
    out.push_back(static_cast<std::byte>((v >> 8) & 0xFFU));
    out.push_back(static_cast<std::byte>((v >> 16) & 0xFFU));
    out.push_back(static_cast<std::byte>((v >> 24) & 0xFFU));
}

void append_u64(std::vector<std::byte>& out, std::uint64_t v) {
    append_u32(out, static_cast<std::uint32_t>(v & 0xFFFFFFFFULL));
    append_u32(out, static_cast<std::uint32_t>(v >> 32));
}

void append_bytes(std::vector<std::byte>& out, std::span<const std::byte> data) {
    out.insert(out.end(), data.begin(), data.end());
}

void ring_efd(int efd) noexcept {
    if (efd < 0) return;
    const std::uint64_t one = 1;
    while (::write(efd, &one, sizeof(one)) < 0 && errno == EINTR) {}
}

void drain_efd(int efd) noexcept {
    if (efd < 0) return;
    std::uint64_t v = 0;
    while (::read(efd, &v, sizeof(v)) > 0 || errno == EINTR) {}
}

} // namespace

// ---------- MuxRemoteControlTransport (Two-Tier Node-level Mux bridge) ----------

struct MuxRemoteControlTransport::NodeLink {
    std::shared_ptr<net::MuxSession> session;
    std::mutex ack_mu;
    std::vector<engine::WorkerAck> acks;
};

MuxRemoteControlTransport::MuxRemoteControlTransport() = default;

MuxRemoteControlTransport::~MuxRemoteControlTransport() {
    for (auto& link : nodes_) {
        if (link && link->session) link->session->close();
    }
}

void MuxRemoteControlTransport::attach_node_session(std::uint32_t node_id,
                                                    std::shared_ptr<net::MuxSession> session) {
    if (!session) throw std::invalid_argument("MuxRemoteControlTransport null session");
    if (node_id >= nodes_.size()) nodes_.resize(node_id + 1);
    auto link       = std::make_shared<NodeLink>();
    link->session   = session;
    nodes_[node_id] = link;

    session->set_callbacks(
        [link](net::MuxFrame frame) {
            if (frame.header.tag != net::MuxTag::ControlAck || frame.payload.size() < 20) return;
            const std::byte* p = frame.payload.data();
            engine::WorkerAck ack;
            ack.rank               = read_u32_le(p + 0);
            ack.status             = static_cast<std::int32_t>(read_u32_le(p + 4));
            ack.step_seq           = read_u64_le(p + 8);
            const std::uint32_t pl = read_u32_le(p + 16);
            if (20U + pl <= frame.payload.size() && pl > 0) {
                ack.payload.assign(frame.payload.begin() + 20, frame.payload.begin() + 20 + pl);
            }
            std::lock_guard lk(link->ack_mu);
            link->acks.push_back(std::move(ack));
        },
        [](std::string) {});
    session->start();
}

void MuxRemoteControlTransport::bind_proxy_session(engine::NodeProxy& proxy,
                                                   std::shared_ptr<net::MuxSession> session) {
    if (!session) throw std::invalid_argument("bind_proxy_session null session");

    // Eventfd-driven asynchronous relay decouples SHM fan-out and arbitrary multi-ACK collection
    // (Ready, DecisionNeeded, split tokens_ready + device_retired, WorkerError) from Asio I/O
    // with <5 us wakeup latency and zero busy-spin.
    struct ProxyRelay {
        engine::NodeProxy& proxy;
        std::weak_ptr<net::MuxSession> weak_sess;
        std::atomic<bool> stop{false};
        int wake_efd = -1;
        std::mutex mu;
        std::deque<engine::NodeEnvelope> pending_envelopes;
        std::thread relay_thread;

        ProxyRelay(engine::NodeProxy& p, std::weak_ptr<net::MuxSession> ws)
            : proxy(p), weak_sess(std::move(ws)) {
            wake_efd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
            if (wake_efd < 0) throw std::runtime_error("ProxyRelay: eventfd() failed");
            relay_thread = std::thread([this]() { run(); });
        }

        ~ProxyRelay() {
            shutdown();
            if (wake_efd >= 0) ::close(wake_efd);
        }

        void shutdown() {
            stop.store(true, std::memory_order_release);
            ring_efd(wake_efd);
            if (relay_thread.joinable()) relay_thread.join();
        }

        void enqueue_broadcast(engine::NodeEnvelope env) {
            {
                std::lock_guard lk(mu);
                pending_envelopes.push_back(std::move(env));
            }
            ring_efd(wake_efd);
        }

        void run() {
            while (!stop.load(std::memory_order_acquire)) {
                auto s = weak_sess.lock();
                if (!s || !s->alive()) break;

                bool did_work = false;

                std::deque<engine::NodeEnvelope> batch;
                {
                    std::lock_guard lk(mu);
                    batch.swap(pending_envelopes);
                }
                if (!batch.empty()) {
                    did_work = true;
                    for (auto& env : batch) {
                        if (stop.load(std::memory_order_acquire)) break;
                        proxy.on_node_envelope(env);
                    }
                }

                const auto acks = proxy.poll_relayed_acks();
                if (!acks.empty()) {
                    did_work = true;
                    for (const auto& ack : acks) {
                        std::vector<std::byte> out;
                        out.reserve(20 + ack.payload.size());
                        append_u32(out, ack.rank);
                        append_u32(out, static_cast<std::uint32_t>(ack.status));
                        append_u64(out, ack.step_seq);
                        append_u32(out, static_cast<std::uint32_t>(ack.payload.size()));
                        append_bytes(out, ack.payload);
                        if (!s->send_frame(0, net::MuxTag::ControlAck, out)) {
                            s->close();
                            stop.store(true, std::memory_order_release);
                            break;
                        }
                    }
                }

                if (did_work) continue;

                // If any local worker died after draining final ACKs (e.g. WorkerError),
                // close the Mux session immediately so Leader fails fast without hanging!
                if (!proxy.all_local_peers_alive()) {
                    s->close();
                    break;
                }

                (void)proxy.wait_relayed_ack_or_wake(wake_efd, 10);
                drain_efd(wake_efd);
            }
        }
    };

    auto relay = std::make_shared<ProxyRelay>(proxy, std::weak_ptr<net::MuxSession>(session));
    session->set_callbacks(
        [relay](net::MuxFrame frame) {
            if (frame.header.tag != net::MuxTag::ControlBroadcast || frame.payload.size() < 20) return;
            const std::byte* p = frame.payload.data();
            std::size_t off    = 0;
            engine::NodeEnvelope env;
            env.node_id = read_u32_le(p + off);
            off += 4;
            env.step_seq = read_u64_le(p + off);
            off += 8;
            const std::uint32_t shared_len = read_u32_le(p + off);
            off += 4;
            const std::uint32_t delta_cnt = read_u32_le(p + off);
            off += 4;
            if (shared_len > frame.payload.size() - off) return;
            env.shared_payload.assign(frame.payload.begin() + off,
                                      frame.payload.begin() + off + shared_len);
            off += shared_len;
            if (static_cast<std::size_t>(delta_cnt) * 8U > frame.payload.size() - off) return;
            env.rank_deltas.reserve(delta_cnt);
            for (std::uint32_t i = 0; i < delta_cnt; ++i) {
                if (frame.payload.size() - off < 8) return;
                const std::uint32_t r = read_u32_le(p + off);
                off += 4;
                const std::uint32_t dl = read_u32_le(p + off);
                off += 4;
                if (dl > frame.payload.size() - off) return;
                engine::RankDelta rd;
                rd.rank = r;
                rd.payload.assign(frame.payload.begin() + off, frame.payload.begin() + off + dl);
                off += dl;
                env.rank_deltas.push_back(std::move(rd));
            }
            relay->enqueue_broadcast(std::move(env));
        },
        [relay](std::string) {
            relay->stop.store(true, std::memory_order_release);
            ring_efd(relay->wake_efd);
        });
    session->start();
}

void MuxRemoteControlTransport::send_to_node(std::uint32_t node_id, std::uint64_t step_seq,
                                             std::span<const std::byte> shared_payload,
                                             std::span<const engine::RankDelta> rank_deltas) {
    if (node_id >= nodes_.size() || !nodes_[node_id] || !nodes_[node_id]->session) return;
    std::vector<std::byte> wire;
    wire.reserve(20 + shared_payload.size() + rank_deltas.size() * 16);
    append_u32(wire, node_id);
    append_u64(wire, step_seq);
    append_u32(wire, static_cast<std::uint32_t>(shared_payload.size()));
    append_u32(wire, static_cast<std::uint32_t>(rank_deltas.size()));
    append_bytes(wire, shared_payload);
    for (const auto& rd : rank_deltas) {
        append_u32(wire, rd.rank);
        append_u32(wire, static_cast<std::uint32_t>(rd.payload.size()));
        append_bytes(wire, rd.payload);
    }
    if (!nodes_[node_id]->session->send_frame(0, net::MuxTag::ControlBroadcast, wire)) {
        nodes_[node_id]->session->close();
    }
}

std::vector<engine::WorkerAck> MuxRemoteControlTransport::poll_acks_from_nodes() {
    std::vector<engine::WorkerAck> out;
    for (auto& link : nodes_) {
        if (!link) continue;
        std::lock_guard lk(link->ack_mu);
        out.insert(out.end(), std::make_move_iterator(link->acks.begin()),
                   std::make_move_iterator(link->acks.end()));
        link->acks.clear();
    }
    return out;
}

bool MuxRemoteControlTransport::node_alive(std::uint32_t node_id) const noexcept {
    if (node_id >= nodes_.size() || !nodes_[node_id] || !nodes_[node_id]->session) return false;
    return nodes_[node_id]->session->alive();
}

} // namespace ninfer::distributed
