if(NOT NINFER_BUILD_ROUTER_ONLY)
  add_library(ninfer_runtime STATIC
    common/runtime_assembly.cpp)
target_include_directories(ninfer_runtime
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ninfer_runtime
  PUBLIC
    ninfer_model_contract
    ninfer_artifact
    ninfer_engine
    ninfer_distributed
    ninfer_frontends
    ninfer_grammar
    ninfer_serve
    ninfer_text)
if(TARGET ninfer_qwen3_5)
  target_link_libraries(ninfer_runtime PRIVATE ninfer_qwen3_5)
  target_compile_definitions(ninfer_runtime PRIVATE NINFER_HAS_MODEL_QWEN3_5=1)
endif()
if(TARGET ninfer_qwen4)
  target_link_libraries(ninfer_runtime PRIVATE ninfer_qwen4)
  target_compile_definitions(ninfer_runtime PRIVATE NINFER_HAS_MODEL_QWEN4=1)
endif()
if(TARGET ninfer_glm5next)
  target_link_libraries(ninfer_runtime PRIVATE ninfer_glm5next)
  target_compile_definitions(ninfer_runtime PRIVATE NINFER_HAS_MODEL_GLM5NEXT=1)
endif()
if(TARGET ninfer_deepseek_v41)
  target_link_libraries(ninfer_runtime PRIVATE ninfer_deepseek_v41)
  target_compile_definitions(ninfer_runtime PRIVATE NINFER_HAS_MODEL_DEEPSEEK_V41=1)
endif()
ninfer_apply_warnings(ninfer_runtime)
ninfer_assert_no_compile_dependency(ninfer_runtime
  ninfer_gpu_runtime
  ninfer_gpu_internal
  ninfer_ops_target_hw
  ninfer_ops_common)

add_library(ninfer_bench_stats STATIC common/bench_stats.cpp)
target_include_directories(ninfer_bench_stats PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ninfer_bench_stats PUBLIC ninfer_base)
ninfer_apply_warnings(ninfer_bench_stats)

if(TARGET ninfer_device)
  add_executable(ninfer-serve ninfer_serve_main.cpp)
  target_link_libraries(ninfer-serve PRIVATE ninfer_runtime ninfer_device)
  ninfer_apply_warnings(ninfer-serve)

  add_executable(ninfer-bench ninfer_bench_main.cpp)
  target_link_libraries(ninfer-bench PRIVATE ninfer_bench_stats ninfer_runtime ninfer_device)
  ninfer_apply_warnings(ninfer-bench)
endif()

  add_executable(ninfer-worker ninfer_worker_main.cpp)
  target_link_libraries(ninfer-worker PRIVATE ninfer_runtime)
  if(TARGET ninfer_device)
    target_link_libraries(ninfer-worker PRIVATE ninfer_device)
    target_compile_definitions(ninfer-worker PRIVATE NINFER_HAS_DEVICE=1)
  endif()
  ninfer_apply_warnings(ninfer-worker)
endif()

add_executable(ninfer-router ninfer_router_main.cpp)
target_link_libraries(ninfer-router PRIVATE ninfer_router_service)
ninfer_apply_warnings(ninfer-router)

# Compile-time architectural guardrail: pure-CPU ninfer-router must never link engine/grammar/serve/runtime/GPU layers.
ninfer_assert_no_link_dependency(ninfer-router
  ninfer_engine
  ninfer_frontend_grammar
  ninfer_grammar
  ninfer_xgrammar
  ninfer_serve
  ninfer_runtime
  ninfer_model_contract
  ninfer_weight_meta
  ninfer_device
  ninfer_artifact
  ninfer_comm
  ninfer_eplb
  ninfer_eplb_core
  ninfer_distributed
  ninfer_models_common
  ninfer_models_dflash
  ninfer_media
  ninfer_qwen_vision
  ninfer_qwen3_5
  ninfer_qwen4
  ninfer_glm5next
  ninfer_deepseek_v41
  ninfer_deepseek_v41_cpu
  ninfer_gpu_driver
  ninfer_gpu_runtime
  ninfer_gpu_internal
)
ninfer_assert_no_link_prefix(ninfer-router
  ninfer_ops_
)
