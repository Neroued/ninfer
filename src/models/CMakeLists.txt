  add_library(ninfer_models_common STATIC
    common/parallel_weights.cpp
    common/decode_graph_suite.cpp
    common/coupled_vocab.cpp
    common/stage_program.cpp)
  target_include_directories(ninfer_models_common
    PUBLIC "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(ninfer_models_common
    PUBLIC
      ninfer_artifact
      ninfer_comm
      ninfer_model_contract
      ninfer_context
      ninfer_device
      ninfer_ops_base
      ninfer_ops_linear
      ninfer_ops_moe
      ninfer_ops_weight_preparer)
  ninfer_apply_warnings(ninfer_models_common)

add_library(ninfer_qwen_vision STATIC
  common/qwen/vision/preprocessor.cpp
  common/qwen/vision/encoder.cpp)
target_include_directories(ninfer_qwen_vision
  PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(ninfer_qwen_vision
  PUBLIC
    ninfer_models_common
    ninfer_media
    ninfer_ops_attention)
ninfer_apply_warnings(ninfer_qwen_vision)

add_subdirectory(qwen3_5)
