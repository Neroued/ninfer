set(NINFER_COMM_TARGET_SOURCES
  transports/noop/noop_comm.cpp
  pipeline_link.cpp
  local_dma_transfer.cpp
  transfer/pd_transfer_hub.cpp
  transfer/staging_pool.cpp
  transfer/tcp_transfer.cpp
  transfer/direct_ipc_transfer.cpp
  moe/local_resident.cpp
  moe/local_offload.cpp
  moe/ep_varlen_a2a.cpp
  moe/ep_dense_agrs.cpp
  targets/rtx5090/register.cpp
)
set(NINFER_COMM_TARGET_LIBS ninfer_ops_moe ninfer_ops_base ninfer_ops_linear)
set(NINFER_COMM_TARGET_INCLUDES "")
set(NINFER_COMM_TARGET_DEFS "")

find_path(NINFER_NCCL_INCLUDE_DIR NAMES nccl.h)
find_library(NINFER_NCCL_LIBRARY NAMES nccl)
if(NINFER_NCCL_INCLUDE_DIR AND NINFER_NCCL_LIBRARY)
  list(APPEND NINFER_COMM_TARGET_SOURCES
    transports/nccl/nccl_comm.cpp
    transports/nccl/varlen_a2a.cu)
  list(APPEND NINFER_COMM_TARGET_LIBS ${NINFER_NCCL_LIBRARY})
  list(APPEND NINFER_COMM_TARGET_INCLUDES ${NINFER_NCCL_INCLUDE_DIR})
  list(APPEND NINFER_COMM_TARGET_DEFS NINFER_COMM_HAS_NCCL=1)
endif()

find_path(NINFER_IBVERBS_INCLUDE_DIR NAMES infiniband/verbs.h)
find_library(NINFER_IBVERBS_LIBRARY NAMES ibverbs)
if(NINFER_IBVERBS_INCLUDE_DIR AND NINFER_IBVERBS_LIBRARY)
  list(APPEND NINFER_COMM_TARGET_SOURCES
    transports/roce_verbs/rdma.cpp
    transports/roce_verbs/collective.cu
    transports/roce_verbs/roce_verbs_comm.cpp
    transfer/rdma_transfer.cpp)
  list(APPEND NINFER_COMM_TARGET_LIBS ${NINFER_IBVERBS_LIBRARY} ${CMAKE_DL_LIBS})
  list(APPEND NINFER_COMM_TARGET_INCLUDES ${NINFER_IBVERBS_INCLUDE_DIR})
  list(APPEND NINFER_COMM_TARGET_DEFS NINFER_COMM_HAS_ROCE_VERBS=1)
endif()
