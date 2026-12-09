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
