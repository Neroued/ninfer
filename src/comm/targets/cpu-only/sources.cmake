set(NINFER_COMM_TARGET_SOURCES
  transports/noop/noop_comm.cpp
  pipeline_link.cpp
  local_dma_transfer.cpp
  transfer/pd_transfer_hub.cpp
  transfer/staging_pool.cpp
  transfer/tcp_transfer.cpp
  targets/cpu-only/register.cpp
)
set(NINFER_COMM_TARGET_LIBS "")
set(NINFER_COMM_TARGET_INCLUDES "")
set(NINFER_COMM_TARGET_DEFS "")
