#include "comm/internal_plugins.h"

namespace ninfer::comm::detail {

void register_target_comm_plugins(CommBackendRegistry& reg) {
    reg.register_plugin(make_noop_comm_plugin());
}

void register_target_moe_plugins(MoeBackendRegistry& /*reg*/) {}

void register_target_transfer_plugins(TransferBackendRegistry& reg) {
    reg.register_plugin(make_tcp_transfer_plugin());
}

} // namespace ninfer::comm::detail
