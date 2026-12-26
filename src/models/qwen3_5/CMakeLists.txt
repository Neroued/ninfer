add_library(ninfer_qwen3_5 STATIC
  config.cpp
  sharding.cpp
  context_schema.cpp
  weights.cpp
  execution/text.cpp
  execution/mtp.cpp
  execution/dflash.cpp
  program/step_meta.cpp
  program/vision.cpp
  program/prefill.cpp
  program/decode.cpp
  program/speculative.cpp
  program/resources.cpp
  program/model_instance.cpp
)
target_include_directories(ninfer_qwen3_5
  PUBLIC "${PROJECT_SOURCE_DIR}/src/models"
)
target_link_libraries(ninfer_qwen3_5
  PUBLIC
    ninfer_model_contract
    ninfer_models_common
    ninfer_models_dflash
  PRIVATE
    ninfer_qwen_vision
    ninfer_ops_base
    ninfer_ops_linear
    ninfer_ops_attention
    ninfer_ops_linear_attention
    ninfer_ops_moe
    ninfer_ops_residual
    ninfer_comm
    ninfer_text
)
ninfer_apply_warnings(ninfer_qwen3_5)

ninfer_assert_no_compile_dependency(ninfer_qwen3_5
  ninfer_gpu_runtime
  ninfer_gpu_internal
  ninfer_ops_target_hw
  ninfer_ops_common
)

ninfer_assert_no_link_dependency(ninfer_qwen3_5
  ninfer_engine
 
  ninfer_frontends
  ninfer_protocol
  ninfer_grammar
  ninfer_distributed
  ninfer_serve
  ninfer_net
)
