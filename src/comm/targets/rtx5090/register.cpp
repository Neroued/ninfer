#include "comm/internal_plugins.h"

namespace ninfer::comm::detail {

void register_target_comm_plugins(CommBackendRegistry& reg) {
    reg.register_plugin(make_noop_comm_plugin());
#ifdef NINFER_COMM_HAS_NCCL
    reg.register_plugin(make_nccl_comm_plugin());
#endif
#ifdef NINFER_COMM_HAS_ROCE_VERBS
    reg.register_plugin(make_roce_verbs_comm_plugin());
#endif
}

void register_target_moe_plugins(MoeBackendRegistry& reg) {
    reg.register_plugin(make_local_resident_moe_plugin());
    reg.register_plugin(make_local_offload_moe_plugin());
    reg.register_plugin(make_ep_varlen_a2a_moe_plugin(100));
    reg.register_plugin(make_ep_dense_agrs_moe_plugin(150));
}

void register_target_transfer_plugins(TransferBackendRegistry& reg) {
    reg.register_plugin(make_direct_ipc_transfer_plugin());
#ifdef NINFER_COMM_HAS_ROCE_VERBS
    reg.register_plugin(make_rdma_gdr_transfer_plugin());
    reg.register_plugin(make_rdma_staged_transfer_plugin());
#endif
    reg.register_plugin(make_tcp_transfer_plugin());
}

} // namespace ninfer::comm::detail
