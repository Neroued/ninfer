#pragma once

#include "ninfer/engine/control_bus.h"
#include "ninfer/net/mux.h"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::distributed {

// Bridge wiring L4 cross-node HierarchicalControlBus over 12B MuxSession frames.
// Lives in ninfer_distributed (NOT ninfer_net) so pure-CPU ninfer-router never links ninfer_engine.
class MuxRemoteControlTransport final : public engine::RemoteControlTransport {
public:
    MuxRemoteControlTransport();
    ~MuxRemoteControlTransport() override;

    void attach_node_session(std::uint32_t node_id, std::shared_ptr<net::MuxSession> session);

    // Server-side helper: binds a NodeProxy to an incoming MuxSession from the Leader.
    static void bind_proxy_session(engine::NodeProxy& proxy, std::shared_ptr<net::MuxSession> session);

    void send_to_node(std::uint32_t node_id, std::uint64_t step_seq,
                      std::span<const std::byte> shared_payload,
                      std::span<const engine::RankDelta> rank_deltas) override;
    [[nodiscard]] std::vector<engine::WorkerAck> poll_acks_from_nodes() override;
    [[nodiscard]] bool node_alive(std::uint32_t node_id) const noexcept override;

private:
    struct NodeLink;
    std::vector<std::shared_ptr<NodeLink>> nodes_;
};

} // namespace ninfer::distributed
