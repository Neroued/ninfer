include("${CMAKE_CURRENT_SOURCE_DIR}/ctrl_sources.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/data_sources.cmake")

add_library(ninfer_eplb_core STATIC
  ${NINFER_EPLB_CORE_SOURCES})
target_include_directories(ninfer_eplb_core PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(ninfer_eplb_core
  PUBLIC ninfer_base ninfer_weight_meta ninfer_model_contract)
ninfer_apply_warnings(ninfer_eplb_core)

add_library(ninfer_eplb STATIC
  ${NINFER_EPLB_RUNTIME_SOURCES}
  $<$<BOOL:${NINFER_HAS_GPU}>:${NINFER_EPLB_GPU_SOURCES}>)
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
