#pragma once

#include "ninfer/comm/transfer.h"
#include "ninfer/model/pd_transfer.h"

#include <set>
#include <utility>

namespace ninfer::comm {

// An IPC handle is sufficient to open a mapping later. The current handshake carries
// no importer retirement proof, even when the exporter drops its local window entry.
class IpcExports {
public:
    void record(const TransferPeerKey& peer) {
        peers_.emplace(peer.instance_id, peer.incarnation_epoch);
    }
    void record_unattributed() noexcept { unattributed_ = true; }

    [[nodiscard]] model::InboundDrainStatus disconnect_inbound(std::uint64_t instance_id,
                                                               std::uint64_t epoch) const {
        return unattributed_ || peers_.contains({instance_id, epoch})
                   ? model::InboundDrainStatus::Pending
                   : model::InboundDrainStatus::Drained;
    }

private:
    std::set<std::pair<std::uint64_t, std::uint64_t>> peers_;
    bool unattributed_ = false;
};

} // namespace ninfer::comm
