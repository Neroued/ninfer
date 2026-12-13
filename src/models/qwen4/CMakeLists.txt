add_library(ninfer_qwen4 STATIC
  config.cpp
  expert_priority.cpp
  sharding.cpp
  context_schema.cpp
  weights.cpp
  ple/parameters.cpp
  ple/hash.cpp
  ple/host_table.cpp
  ple/disk_table.cpp
  ple/upload.cpp
  ple/pipeline.cpp
)
target_include_directories(ninfer_qwen4
  PUBLIC "${PROJECT_SOURCE_DIR}/src/models"
)
target_link_libraries(ninfer_qwen4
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
ninfer_apply_warnings(ninfer_qwen4)

ninfer_assert_no_compile_dependency(ninfer_qwen4
  ninfer_gpu_runtime
  ninfer_gpu_internal
)

ninfer_assert_no_link_dependency(ninfer_qwen4
  ninfer_engine
  ninfer_frontends
  ninfer_protocol
  ninfer_grammar
  ninfer_distributed
  ninfer_serve
  ninfer_net
)
