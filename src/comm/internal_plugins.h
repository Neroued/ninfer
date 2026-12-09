#pragma once

#include "ninfer/comm/collective.h"
#include "ninfer/comm/moe.h"

#include <memory>

namespace ninfer::comm::detail {

// Target-owned plugin registration hooks (implemented in src/comm/targets/${NINFER_TARGET}/register.cpp).
void register_target_comm_plugins(CommBackendRegistry& reg);
void register_target_moe_plugins(MoeBackendRegistry& reg);

// Plugin factories compiled only into targets that pull in their transport/moe sources.
[[nodiscard]] std::shared_ptr<CommBackendPlugin> make_noop_comm_plugin();
[[nodiscard]] std::shared_ptr<CommBackendPlugin> make_nccl_comm_plugin();
[[nodiscard]] std::shared_ptr<CommBackendPlugin> make_roce_verbs_comm_plugin();

} // namespace ninfer::comm::detail
