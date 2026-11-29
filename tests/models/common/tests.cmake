ninfer_add_test(ninfer_batch_execution_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_batch.cpp"
  LIBRARIES ninfer_model_control)

ninfer_add_test(ninfer_sequence_parallel_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sequence_parallel.cpp"
  LIBRARIES ninfer_model_execution)

ninfer_add_test(ninfer_parallel_weights_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_parallel_weights.cpp"
  LIBRARIES ninfer_model_execution ninfer_artifact ninfer::json)

ninfer_add_test(ninfer_distributed_moe_policy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_distributed_moe_policy.cpp"
  LIBRARIES ninfer_model_loading ninfer_model_execution)
if(NINFER_ENABLE_DISTRIBUTED)
  target_compile_definitions(ninfer_distributed_moe_policy_test PRIVATE NINFER_ENABLE_DISTRIBUTED=1)
endif()
set_tests_properties(ninfer_distributed_moe_policy_test PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES=" TIMEOUT 30)

ninfer_add_test(ninfer_qwen_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/qwen/test_frontend.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_control ninfer_core ninfer::json)

ninfer_add_test(ninfer_qwen_tool_constraints_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/qwen/test_tool_constraints.cpp"
  LIBRARIES ninfer_model_control ninfer_grammar ninfer::json)

add_test(NAME ninfer_qwen_tool_schema_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "NINFER_TOOL_PROBE=$<TARGET_FILE:ninfer_qwen_tool_constraints_test>"
    ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/qwen/test_tool_schema.py")

ninfer_add_test(ninfer_qwen_visual_scatter_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/qwen/test_visual_scatter.cpp"
  LIBRARIES ninfer_model_execution ninfer_core)

ninfer_add_test(ninfer_context_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/context/test_store.cpp"
  LIBRARIES ninfer_model_execution ninfer_core)

ninfer_add_test(ninfer_kv_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/context/test_kv_cache.cpp"
  LIBRARIES ninfer_model_execution ninfer_core)

ninfer_add_test(ninfer_kv_history_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/context/test_kv_history.cpp"
  LIBRARIES ninfer_model_execution ninfer_core)

ninfer_add_test(ninfer_recovery_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/context/test_recovery.cpp"
  LIBRARIES ninfer_model_control)

ninfer_add_test(ninfer_prefix_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/context/test_prefix.cpp"
  LIBRARIES ninfer_model_control)

ninfer_add_test(ninfer_context_conversion_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/context/test_conversion.cpp"
  LIBRARIES ninfer_model_control)

ninfer_add_test(ninfer_tool_call_parser_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/qwen/test_tool_call_parser.cpp"
  LIBRARIES ninfer_model_control ninfer::json)

set_tests_properties(ninfer_context_store_test ninfer_kv_history_test ninfer_kv_cache_test
  ninfer_qwen_visual_scatter_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")

ninfer_add_test(ninfer_vision_window_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_window.cpp"
  LIBRARIES ninfer_model_control)

ninfer_add_test(ninfer_token_input_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_token_input.cpp"
  LIBRARIES ninfer_model_control)

ninfer_add_test(ninfer_speculative_round_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_round_plan.cpp"
  LIBRARIES ninfer_model_control)
ninfer_add_test(ninfer_speculative_controller_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_controller.cpp"
  LIBRARIES ninfer_model_control)
ninfer_add_test(ninfer_optional_context_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/context/test_optional.cpp"
  LIBRARIES ninfer_model_control)

ninfer_add_test(ninfer_decode_graph_suite_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_decode_graph_suite.cu"
  LIBRARIES ninfer_model_execution ninfer_core)
set_tests_properties(ninfer_decode_graph_suite_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")
