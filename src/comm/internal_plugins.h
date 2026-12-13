#pragma once

#include "ninfer/comm/collective.h"
#include "ninfer/comm/moe.h"
#include "ninfer/comm/transfer.h"

#include <memory>
#include <string_view>

namespace ninfer::comm::detail {

// Target-owned plugin registration hooks (implemented in src/comm/targets/${NINFER_TARGET}/register.cpp).
void register_target_comm_plugins(CommBackendRegistry& reg);
void register_target_moe_plugins(MoeBackendRegistry& reg);
void register_target_transfer_plugins(TransferBackendRegistry& reg);

// Plugin factories compiled only into targets that pull in their transport/moe sources.
[[nodiscard]] std::shared_ptr<CommBackendPlugin> make_noop_comm_plugin();
[[nodiscard]] std::shared_ptr<CommBackendPlugin>
make_nccl_comm_plugin(std::string_view label = "nccl");
[[nodiscard]] std::shared_ptr<CommBackendPlugin> make_roce_verbs_comm_plugin();

[[nodiscard]] std::shared_ptr<TransferBackendPlugin> make_tcp_transfer_plugin();
[[nodiscard]] std::shared_ptr<TransferBackendPlugin> make_direct_ipc_transfer_plugin();
[[nodiscard]] std::shared_ptr<TransferBackendPlugin> make_rdma_gdr_transfer_plugin();
[[nodiscard]] std::shared_ptr<TransferBackendPlugin> make_rdma_staged_transfer_plugin();

} // namespace ninfer::comm::detail
