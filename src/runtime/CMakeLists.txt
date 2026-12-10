add_library(ninfer_runtime STATIC
  assembly.cpp)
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
if(NINFER_HAS_GPU)
  target_link_libraries(ninfer_runtime PRIVATE ninfer_qwen3_5)
  target_compile_definitions(ninfer_runtime PRIVATE NINFER_RUNTIME_HAS_GPU=1)
endif()
ninfer_apply_warnings(ninfer_runtime)
