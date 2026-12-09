#include "comm/internal_plugins.h"

namespace ninfer::comm::detail {

void register_target_comm_plugins(CommBackendRegistry& reg) {
    reg.register_plugin(make_noop_comm_plugin());
    reg.register_plugin(make_nccl_comm_plugin());
    reg.register_plugin(make_roce_verbs_comm_plugin());
}

void register_target_moe_plugins(MoeBackendRegistry& reg) {
    reg.register_plugin(make_local_resident_moe_plugin());
    reg.register_plugin(make_local_offload_moe_plugin());
    reg.register_plugin(make_ep_varlen_a2a_moe_plugin());
    reg.register_plugin(make_ep_dense_agrs_moe_plugin());
}

} // namespace ninfer::comm::detail
