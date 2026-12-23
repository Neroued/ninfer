find_path(NINFER_NCCL_INCLUDE_DIR NAMES nccl.h REQUIRED)
find_library(NINFER_NCCL_LIBRARY NAMES nccl REQUIRED)
find_path(NINFER_IBVERBS_INCLUDE_DIR NAMES infiniband/verbs.h REQUIRED)
find_library(NINFER_IBVERBS_LIBRARY NAMES ibverbs REQUIRED)

set(NINFER_COMM_TARGET_SOURCES
  transports/noop/noop_comm.cpp
  transports/nccl/nccl_comm.cpp
  transports/nccl/varlen_a2a.cu
  transports/roce_verbs/rdma.cpp
  transports/roce_verbs/collective.cu
  transports/roce_verbs/roce_verbs_comm.cpp
  pipeline_link.cpp
  local_dma_transfer.cpp
  transfer/pd_transfer_hub.cpp
  transfer/staging_pool.cpp
  transfer/tcp_transfer.cpp
  transfer/direct_ipc_transfer.cpp
  transfer/rdma_transfer.cpp
  moe/local_resident.cpp
  moe/local_offload.cpp
  moe/ep_varlen_a2a.cpp
  moe/ep_dense_agrs.cpp
  targets/spark/register.cpp
)
set(NINFER_COMM_TARGET_LIBS
  ninfer_ops_moe
  ninfer_ops_base
  ninfer_ops_linear
  ${NINFER_NCCL_LIBRARY}
  ${NINFER_IBVERBS_LIBRARY}
  ${CMAKE_DL_LIBS}
)
set(NINFER_COMM_TARGET_INCLUDES
  ${NINFER_NCCL_INCLUDE_DIR}
  ${NINFER_IBVERBS_INCLUDE_DIR}
)
set(NINFER_COMM_TARGET_DEFS
  NINFER_COMM_HAS_NCCL=1
  NINFER_COMM_HAS_ROCE_VERBS=1
)
