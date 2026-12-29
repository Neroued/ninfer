add_library(ninfer_ngram STATIC
  common/ngram/table.cpp
  common/ngram/host_table.cpp
  common/ngram/disk_table.cpp
  common/ngram/device_table.cpp
  common/ngram/placement.cpp
  common/ngram/driver.cpp)
target_include_directories(ninfer_ngram PUBLIC "${PROJECT_SOURCE_DIR}/src/models")
target_link_libraries(ninfer_ngram
  PUBLIC ninfer_artifact ninfer_comm ninfer_io
  PRIVATE ninfer_internal_containers)
ninfer_apply_warnings(ninfer_ngram)
ninfer_assert_no_compile_dependency(ninfer_ngram
  ninfer_gpu_runtime ninfer_gpu_internal ninfer_ops_target_hw ninfer_ops_common)

if(TARGET ninfer_ops_base AND TARGET ninfer_ops_linear AND TARGET ninfer_ops_moe)
  add_library(ninfer_models_common STATIC
    common/parallel_weights.cpp
    common/eplb_host.cpp
    common/decode_graph_suite.cpp
    common/coupled_vocab.cpp
    common/stage_program.cpp
    common/step_meta.cpp
    common/step_meta_layout.cpp
    common/qwen/sampling_defaults.cpp
    common/memory_setup.cpp
    common/vision/output_pool.cpp)
  target_include_directories(ninfer_models_common
    PUBLIC "${PROJECT_SOURCE_DIR}/src/models")
  target_link_libraries(ninfer_models_common
    PUBLIC
      ninfer_artifact
      ninfer_comm
      ninfer_eplb
      ninfer_model_contract
      ninfer_context
      ninfer_device
      ninfer_ops_base
      ninfer_ops_linear
      ninfer_ops_moe
      ninfer_ops_weight_preparer)
  ninfer_apply_warnings(ninfer_models_common)

  ninfer_assert_no_compile_dependency(ninfer_models_common
    ninfer_gpu_runtime
    ninfer_gpu_internal
    ninfer_ops_target_hw
    ninfer_ops_common
  )

  ninfer_assert_no_link_dependency(ninfer_models_common
    ninfer_engine
    ninfer_frontends
    ninfer_protocol
    ninfer_grammar
    ninfer_distributed
    ninfer_serve
    ninfer_net
  )

  if(TARGET ninfer_ops_attention)
    add_library(ninfer_qwen_vision STATIC
      common/qwen/audio/sharding.cpp
      common/qwen/audio/encoder.cpp
      common/qwen/tts/synthesizer.cpp
      common/qwen/vision/preprocessor.cpp
      common/qwen/vision/media_cache.cpp
      common/qwen/vision/sharding.cpp
      common/qwen/vision/encoder.cpp)
    target_include_directories(ninfer_qwen_vision
      PUBLIC "${PROJECT_SOURCE_DIR}/src/models")
    target_link_libraries(ninfer_qwen_vision
      PUBLIC
        ninfer_models_common
        ninfer_media
        ninfer_ops_attention)
    ninfer_apply_warnings(ninfer_qwen_vision)
    ninfer_assert_no_compile_dependency(ninfer_qwen_vision
      ninfer_gpu_runtime
      ninfer_gpu_internal
      ninfer_ops_target_hw
      ninfer_ops_common)
    ninfer_assert_no_link_dependency(ninfer_qwen_vision
      ninfer_engine
      ninfer_frontends
      ninfer_protocol
      ninfer_grammar
      ninfer_distributed
      ninfer_serve
      ninfer_net)

    if(TARGET ninfer_ops_residual)
      add_library(ninfer_models_dflash STATIC
        common/dflash/config.cpp
        common/dflash/pp_relay.cpp
        common/dflash/executor.cpp)
      target_include_directories(ninfer_models_dflash
        PUBLIC "${PROJECT_SOURCE_DIR}/src/models")
      target_link_libraries(ninfer_models_dflash
        PUBLIC
          ninfer_models_common
          ninfer_ops_attention
          ninfer_ops_residual)
      ninfer_apply_warnings(ninfer_models_dflash)
      ninfer_assert_no_compile_dependency(ninfer_models_dflash
        ninfer_gpu_runtime
        ninfer_gpu_internal
        ninfer_ops_target_hw
        ninfer_ops_common)
      ninfer_assert_no_link_dependency(ninfer_models_dflash
        ninfer_engine
        ninfer_frontends
        ninfer_protocol
        ninfer_grammar
        ninfer_distributed
        ninfer_serve
        ninfer_net)
    endif()

    if(TARGET ninfer_ops_linear_attention AND TARGET ninfer_models_dflash)
      add_subdirectory(qwen3_5)
      add_subdirectory(qwen4)
      add_subdirectory(glm5next)
    endif()
  endif()
endif()

add_subdirectory(deepseek_v41)
