#pragma once

#include "ninfer/comm/transfer.h"
#include "ninfer/engine/background.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::engine {

// Adapts L1 comm::LocalDmaTransferEngine to Stage I engine::TransferSubmitter for single-GPU
// L3 DemoteD2H / PromoteH2D async DMA (throttled natively by HostTransferPacer).
class LocalCopyTransferSubmitter final : public TransferSubmitter {
public:
    explicit LocalCopyTransferSubmitter(comm::LocalDmaTransferEngine& dma_engine) noexcept
        : dma_engine_(dma_engine) {}

    [[nodiscard]] bool submit_copies(std::uint64_t transfer_id,
                                     std::span<const context::TransferCopy> copies) override {
        return dma_engine_.submit_copies(transfer_id, copies);
    }

    [[nodiscard]] std::vector<std::uint64_t> poll_completed() override {
        return dma_engine_.poll_completed();
    }

    [[nodiscard]] bool request_release_export_lease(context::PeerId /*prefill_peer*/,
                                                    std::uint64_t /*export_lease_id*/) override {
        return false;
    }

private:
    comm::LocalDmaTransferEngine& dma_engine_;
};

} // namespace ninfer::engine
