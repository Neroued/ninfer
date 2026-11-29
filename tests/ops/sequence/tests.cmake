ninfer_add_op_test(ninfer_sequence_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/ragged_prefix.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/masked_block.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/autoregressive_round.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/verify.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/causal_pairs.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_lookahead_device_step_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lookahead_device_step.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/lookahead_sim.cu"
  LIBRARIES ninfer_ops)
