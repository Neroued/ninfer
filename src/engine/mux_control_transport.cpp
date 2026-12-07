#include "ninfer/engine/mux_control_transport.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ninfer::net {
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

} // namespace

// ---------- MuxRemoteControlTransport (Step 3 <-> Step 4 bridge) ----------

struct MuxRemoteControlTransport::NodeLink {
    std::shared_ptr<MuxSession> session;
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
                                                    std::shared_ptr<MuxSession> session) {
    if (!session) throw std::invalid_argument("MuxRemoteControlTransport null session");
    if (node_id >= nodes_.size()) nodes_.resize(node_id + 1);
    auto link       = std::make_shared<NodeLink>();
    link->session   = session;
    nodes_[node_id] = link;

    session->set_callbacks(
        [link](MuxFrame frame) {
            if (frame.header.tag != MuxTag::ControlAck || frame.payload.size() < 20) return;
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
                                                   std::shared_ptr<MuxSession> session) {
    if (!session) throw std::invalid_argument("bind_proxy_session null session");
    std::weak_ptr<MuxSession> weak_sess = session;
    session->set_callbacks(
        [&proxy, weak_sess](MuxFrame frame) {
            if (frame.header.tag != MuxTag::ControlBroadcast || frame.payload.size() < 20) return;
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
            if (off + shared_len > frame.payload.size()) return;
            env.shared_payload.assign(frame.payload.begin() + off,
                                      frame.payload.begin() + off + shared_len);
            off += shared_len;
            env.rank_deltas.reserve(delta_cnt);
            for (std::uint32_t i = 0; i < delta_cnt; ++i) {
                if (off + 8 > frame.payload.size()) return;
                const std::uint32_t r = read_u32_le(p + off);
                off += 4;
                const std::uint32_t dl = read_u32_le(p + off);
                off += 4;
                if (off + dl > frame.payload.size()) return;
                engine::RankDelta rd;
                rd.rank = r;
                rd.payload.assign(frame.payload.begin() + off, frame.payload.begin() + off + dl);
                off += dl;
                env.rank_deltas.push_back(std::move(rd));
            }
            proxy.on_node_envelope(env);

            // Collect local worker ACKs for this step (typically < 15 us over SHM) and relay back.
            if (auto s = weak_sess.lock()) {
                const std::size_t expected = proxy.global_ranks().size();
                std::size_t sent           = 0;
                const auto deadline =
                    std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
                while (sent < expected && s->alive() &&
                       std::chrono::steady_clock::now() < deadline) {
                    const auto acks = proxy.poll_relayed_acks();
                    for (const auto& ack : acks) {
                        std::vector<std::byte> out;
                        out.reserve(20 + ack.payload.size());
                        append_u32(out, ack.rank);
                        append_u32(out, static_cast<std::uint32_t>(ack.status));
                        append_u64(out, ack.step_seq);
                        append_u32(out, static_cast<std::uint32_t>(ack.payload.size()));
                        append_bytes(out, ack.payload);
                        (void)s->send_frame(0, MuxTag::ControlAck, out);
                        if (ack.step_seq == env.step_seq) ++sent;
                    }
                    if (sent < expected) std::this_thread::yield();
                }
            }
        },
        [](std::string) {});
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
    (void)nodes_[node_id]->session->send_frame(0, MuxTag::ControlBroadcast, wire);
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

} // namespace ninfer::net
