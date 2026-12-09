add_executable(ninfer-serve ninfer_serve_main.cpp)

add_executable(ninfer-worker ninfer_worker_main.cpp)
target_link_libraries(ninfer-worker PRIVATE ninfer_distributed)
ninfer_apply_warnings(ninfer-worker)
target_link_libraries(ninfer-serve PRIVATE ninfer_serve)
ninfer_apply_warnings(ninfer-serve)

add_executable(ninfer-router ninfer_router_main.cpp)
target_link_libraries(ninfer-router PRIVATE ninfer_router_service)
ninfer_apply_warnings(ninfer-router)

# Compile-time architectural guardrail: pure-CPU ninfer-router must never link engine/grammar/serve/GPU layers.
ninfer_assert_no_link_dependency(ninfer-router
  ninfer_engine
  ninfer_engine_net
  ninfer_grammar
  ninfer_xgrammar
  ninfer_serve
  ninfer_weight_meta
  ninfer_device
  ninfer_artifact
  ninfer_comm
  ninfer_distributed
  ninfer_models_common
  CUDA::cudart
)
