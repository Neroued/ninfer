set(NINFER_COMM_TARGET_CMAKE "${CMAKE_CURRENT_SOURCE_DIR}/targets/${NINFER_TARGET}/sources.cmake")
if(NOT EXISTS "${NINFER_COMM_TARGET_CMAKE}")
  message(FATAL_ERROR "No comm target implementation for NINFER_TARGET=${NINFER_TARGET}")
endif()
include("${NINFER_COMM_TARGET_CMAKE}")

add_library(ninfer_comm STATIC
  registry.cpp
  ${NINFER_COMM_TARGET_SOURCES})

target_include_directories(ninfer_comm
  PRIVATE "${PROJECT_SOURCE_DIR}/src" ${NINFER_COMM_TARGET_INCLUDES})

target_link_libraries(ninfer_comm
  PUBLIC ninfer_base ninfer_context ninfer_weight_meta ninfer_model_contract
  PRIVATE
    $<$<BOOL:${NINFER_HAS_GPU}>:ninfer_device>
    $<$<BOOL:${NINFER_HAS_GPU}>:ninfer_cuda_internal>
    $<$<BOOL:${NINFER_HAS_GPU}>:ninfer_ops_moe>
    $<$<BOOL:${NINFER_HAS_GPU}>:ninfer_ops_base>
    ${NINFER_COMM_TARGET_LIBS})

target_compile_definitions(ninfer_comm
  PRIVATE NINFER_HAS_GPU=${NINFER_HAS_GPU} ${NINFER_COMM_TARGET_DEFS})
if(NINFER_HAS_GPU)
  ninfer_cuda_library(ninfer_comm)
endif()
ninfer_apply_target_private_defines(ninfer_comm)
ninfer_apply_warnings(ninfer_comm)
