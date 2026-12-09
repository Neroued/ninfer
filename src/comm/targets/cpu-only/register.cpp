#include "comm/internal_plugins.h"

namespace ninfer::comm::detail {

void register_target_comm_plugins(CommBackendRegistry& reg) {
    reg.register_plugin(make_noop_comm_plugin());
}

void register_target_moe_plugins(MoeBackendRegistry& /*reg*/) {}

} // namespace ninfer::comm::detail
