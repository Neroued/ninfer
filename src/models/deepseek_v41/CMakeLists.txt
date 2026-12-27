# Pure-CPU DeepSeek-V4.1 foundation library (config, context_schema, sharding, engram_hasher, vision preprocess).
add_library(ninfer_deepseek_v41_cpu STATIC
  config.cpp
  context_schema.cpp
  sharding.cpp
  engram_hasher.cpp
  vision/preprocessor_config.cpp
  vision/preprocessor.cpp
  vision/media_cache.cpp
)
target_include_directories(ninfer_deepseek_v41_cpu
  PUBLIC "${PROJECT_SOURCE_DIR}/src/models"
)
target_link_libraries(ninfer_deepseek_v41_cpu
  PUBLIC
    ninfer_base
    ninfer_context
    ninfer_weight_meta
    ninfer_model_contract
    ninfer_artifact
    ninfer_ngram
    ninfer_media
    ninfer_text
)
ninfer_apply_warnings(ninfer_deepseek_v41_cpu)
ninfer_assert_no_compile_dependency(ninfer_deepseek_v41_cpu
  ninfer_gpu_runtime
  ninfer_gpu_internal
  ninfer_ops_target_hw
  ninfer_ops_common
)
ninfer_assert_no_link_dependency(ninfer_deepseek_v41_cpu
  ninfer_engine
  ninfer_frontends
  ninfer_protocol
  ninfer_grammar
  ninfer_distributed
  ninfer_serve
  ninfer_net
)

if(TARGET ninfer_models_common AND TARGET ninfer_ops_attention AND TARGET ninfer_ops_residual)
  add_library(ninfer_deepseek_v41 STATIC
    weights.cpp
    vision/encoder.cpp
    vision/runner.cpp
    execution/engram.cpp
    execution/ffn.cpp
    execution/csa2.cpp
    execution/dspark.cpp
    execution/text.cpp
    program/step_meta.cpp
    program/resources.cpp
    program/prefill.cpp
    program/decode.cpp
    program/speculative.cpp
    program/model_instance.cpp
  )
  target_include_directories(ninfer_deepseek_v41
    PUBLIC "${PROJECT_SOURCE_DIR}/src/models"
  )
  target_link_libraries(ninfer_deepseek_v41
    PUBLIC
      ninfer_deepseek_v41_cpu
      ninfer_model_contract
      ninfer_models_common
      ninfer_ngram
    PRIVATE
      ninfer_media
      ninfer_ops_base
      ninfer_ops_linear
      ninfer_ops_attention
      ninfer_ops_moe
      ninfer_ops_residual
      ninfer_comm
      ninfer_text
  )
  ninfer_apply_warnings(ninfer_deepseek_v41)

  ninfer_assert_no_compile_dependency(ninfer_deepseek_v41
    ninfer_gpu_runtime
    ninfer_gpu_internal
    ninfer_ops_target_hw
    ninfer_ops_common
  )

  ninfer_assert_no_link_dependency(ninfer_deepseek_v41
    ninfer_engine
    ninfer_frontends
    ninfer_protocol
    ninfer_grammar
    ninfer_distributed
    ninfer_serve
    ninfer_net
  )
endif()
