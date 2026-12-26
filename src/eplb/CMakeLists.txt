add_library(ninfer_eplb_core STATIC
  curve_fit.cpp
  calib_cache.cpp
  planner.cpp
  lockstep.cpp)
target_include_directories(ninfer_eplb_core PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(ninfer_eplb_core
  PUBLIC ninfer_base ninfer_weight_meta ninfer_model_contract)
ninfer_apply_warnings(ninfer_eplb_core)
ninfer_assert_no_compile_dependency(ninfer_eplb_core
  ninfer_gpu_runtime
  ninfer_gpu_internal
  ninfer_ops_target_hw
  ninfer_ops_common)

add_library(ninfer_eplb STATIC
  runtime.cpp
  $<$<BOOL:${NINFER_HAS_GPU}>:calibrator.cu>
  $<$<BOOL:${NINFER_HAS_GPU}>:transfer_channel.cpp>
  $<$<BOOL:${NINFER_HAS_GPU}>:slot_pack_kernels.cu>)
target_include_directories(ninfer_eplb PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(ninfer_eplb
  PUBLIC
    ninfer_eplb_core
    ninfer_comm
  PRIVATE
    $<$<BOOL:${NINFER_HAS_GPU}>:ninfer_device>
    $<$<BOOL:${NINFER_HAS_GPU}>:ninfer_ops_moe>
    $<$<BOOL:${NINFER_HAS_GPU}>:ninfer_gpu_internal>)
target_compile_definitions(ninfer_eplb PRIVATE NINFER_HAS_GPU=${NINFER_HAS_GPU})
if(NINFER_HAS_GPU)
  ninfer_gpu_library(ninfer_eplb)
endif()
ninfer_apply_target_private_defines(ninfer_eplb)
ninfer_apply_warnings(ninfer_eplb)
