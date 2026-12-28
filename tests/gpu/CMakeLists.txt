function(ninfer_add_gpu_test name)
  cmake_parse_arguments(ARG "" "TIMEOUT" "SOURCES;LIBS;DEFS" ${ARGN})
  add_executable(${name} ../unit_cpu/main.cpp ${ARG_SOURCES})
  target_link_libraries(${name} PRIVATE ${ARG_LIBS} ninfer_gpu_internal ninfer::doctest)
  if(ARG_DEFS)
    target_compile_definitions(${name} PRIVATE ${ARG_DEFS})
  endif()
  ninfer_gpu_library(${name})
  ninfer_apply_warnings(${name})
  add_test(NAME ${name} COMMAND ${name})
  if(ARG_TIMEOUT)
    set_tests_properties(${name} PROPERTIES TIMEOUT ${ARG_TIMEOUT} LABELS "gpu;gpu_runtime")
  else()
    set_tests_properties(${name} PROPERTIES TIMEOUT 120 LABELS "gpu;gpu_runtime")
  endif()
endfunction()

ninfer_add_gpu_test(test_device_primitives
  SOURCES test_device_primitives.cu
  LIBS ninfer_device
  DEFS "NINFER_HAS_GPU_VMM=${NINFER_HAS_GPU_VMM}"
)

ninfer_add_gpu_test(test_artifact_gpu
  SOURCES test_artifact_gpu.cu
  LIBS ninfer_device ninfer_artifact
  TIMEOUT 180
)

ninfer_add_gpu_test(test_comm_local_transfer
  SOURCES test_comm_local_transfer.cu
  LIBS ninfer_device ninfer_comm ninfer_engine
)

set(_ninfer_event_create_symbol "cudaEventCreateWithFlags")
if(DEFINED NINFER_GPU_EVENT_CREATE_SYMBOL AND NOT NINFER_GPU_EVENT_CREATE_SYMBOL STREQUAL "")
  set(_ninfer_event_create_symbol "${NINFER_GPU_EVENT_CREATE_SYMBOL}")
endif()
target_link_options(test_comm_local_transfer PRIVATE "$<HOST_LINK:LINKER:--wrap=${_ninfer_event_create_symbol}>")

ninfer_add_gpu_test(test_gpu_execution_e2e
  SOURCES test_gpu_execution_e2e.cu
  LIBS ninfer_device ninfer_comm ninfer_engine ninfer_frontends ninfer_serve
  TIMEOUT 180
)

if(TARGET ninfer_ops_moe AND TARGET ninfer_ops_base)
  ninfer_add_gpu_test(test_moe_local_offload
    SOURCES test_moe_local_offload.cu
    LIBS ninfer_device ninfer_comm ninfer_ops_moe ninfer_ops_base ninfer_ops_weight_preparer
    TIMEOUT 180
  )
endif()

if(TARGET ninfer_glm5next AND TARGET ninfer_ops_base AND TARGET ninfer_ops_linear AND TARGET ninfer_ops_attention)
  ninfer_add_gpu_test(test_glm5next_vision
    SOURCES
      test_glm5next_vision.cpp
    LIBS
      ninfer_glm5next
      ninfer_device
      ninfer_comm
      ninfer_ops_base
      ninfer_ops_linear
      ninfer_ops_attention
    TIMEOUT 180
  )
endif()

if(TARGET ninfer_models_dflash)
  ninfer_add_gpu_test(test_coupled_vocab_and_dflash_vtp
    SOURCES test_coupled_vocab_and_dflash_vtp.cpp
    LIBS ninfer_models_dflash
    TIMEOUT 180
  )
endif()

ninfer_add_gpu_test(test_eplb_transfer_channel
  SOURCES test_eplb_transfer_channel.cu
  LIBS ninfer_eplb ninfer_models_common ninfer_distributed
)
target_include_directories(test_eplb_transfer_channel PRIVATE "${PROJECT_SOURCE_DIR}/src")
