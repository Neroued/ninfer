add_library(ninfer_comm STATIC
  registry.cpp
  noop_comm.cpp
  local_dma_transfer.cpp
  local_resident_moe.cpp)

target_link_libraries(ninfer_comm
  PUBLIC ninfer_base ninfer_context ninfer_weight_meta ninfer_model_contract
  PRIVATE $<$<BOOL:${NINFER_HAS_GPU}>:ninfer_device> $<$<BOOL:${NINFER_HAS_GPU}>:ninfer_ops_moe> $<$<BOOL:${NINFER_HAS_GPU}>:ninfer_ops_base>)

target_compile_definitions(ninfer_comm PRIVATE NINFER_HAS_GPU=${NINFER_HAS_GPU})
ninfer_apply_warnings(ninfer_comm)
