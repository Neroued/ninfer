add_library(ninfer_glm5next STATIC
  config.cpp
  sharding.cpp
  weights.cpp
  context_schema.cpp
  vision/preprocessor_config.cpp
  vision/preprocessor.cpp
  vision/media_cache.cpp
)
target_include_directories(ninfer_glm5next
  PUBLIC "${PROJECT_SOURCE_DIR}/src/models"
)
target_link_libraries(ninfer_glm5next
  PUBLIC
    ninfer_model_contract
    ninfer_models_common
    ninfer_models_dflash
  PRIVATE
    ninfer_media
    ninfer_ops_base
    ninfer_ops_linear
    ninfer_ops_attention
    ninfer_ops_linear_attention
    ninfer_ops_moe
    ninfer_ops_residual
    ninfer_comm
    ninfer_text
)
ninfer_apply_warnings(ninfer_glm5next)

ninfer_assert_no_compile_dependency(ninfer_glm5next
  ninfer_gpu_runtime
  ninfer_gpu_internal
)

ninfer_assert_no_link_dependency(ninfer_glm5next
  ninfer_engine
  ninfer_frontends
  ninfer_protocol
  ninfer_grammar
  ninfer_distributed
  ninfer_serve
  ninfer_net
)
