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
    // Real 2x DGX Spark (EP=2) measurements show ep_dense_agrs outperforms ep_varlen_a2a
    // at every concurrency point c1/c2/c4/c8 (+12%..+20% Decode, +5%..+7.5% Prefill).
    reg.register_plugin(make_ep_dense_agrs_moe_plugin(150));
    reg.register_plugin(make_ep_varlen_a2a_moe_plugin(100));
}

void register_target_transfer_plugins(TransferBackendRegistry& reg) {
    reg.register_plugin(make_direct_ipc_transfer_plugin());
    reg.register_plugin(make_rdma_gdr_transfer_plugin());
    reg.register_plugin(make_rdma_staged_transfer_plugin());
    reg.register_plugin(make_tcp_transfer_plugin());
}

} // namespace ninfer::comm::detail
