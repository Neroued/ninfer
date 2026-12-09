function(ninfer_add_ops_test target source)
  cmake_parse_arguments(ARG "" "" "LIBS" ${ARGN})
  add_executable(${target} ../unit_cpu/main.cpp ${source})
  target_link_libraries(${target} PRIVATE ${ARG_LIBS} ninfer_ops_test_support ninfer::doctest)
  ninfer_cuda_library(${target})
  ninfer_apply_warnings(${target})
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES TIMEOUT 300)
endfunction()

ninfer_add_ops_test(test_ops_linear linear/test_linear.cu
  LIBS ninfer_ops_linear ninfer_ops_weight_preparer)
ninfer_add_ops_test(test_ops_linear_pool linear/test_linear_pool.cu
  LIBS ninfer_ops_linear)

ninfer_add_ops_test(test_ops_base base/test_base_wave1a.cu
  LIBS ninfer_ops_base)
ninfer_add_ops_test(test_ops_base_packet base/test_base_packet_interop.cu
  LIBS ninfer_ops_base ninfer_ops_linear)

ninfer_add_ops_test(test_ops_base_rope_kv base/test_base_wave1b.cu
  LIBS ninfer_ops_base)

ninfer_add_ops_test(test_ops_base_decode base/test_base_wave1c.cu
  LIBS ninfer_ops_base)

ninfer_add_ops_test(test_ops_attention_noncausal attention/test_attention_noncausal.cu
  LIBS ninfer_ops_attention)

ninfer_add_ops_test(test_ops_attention_context_swa attention/test_attention_context_swa.cu
  LIBS ninfer_ops_attention)

ninfer_add_ops_test(test_ops_attention_causal attention/test_attention_causal.cu
  LIBS ninfer_ops_attention ninfer_ops_base)

ninfer_add_ops_test(test_ops_linear_attention_causal_conv linear_attention/test_causal_conv.cu
  LIBS ninfer_ops_linear_attention)

ninfer_add_ops_test(test_ops_linear_attention_gdn linear_attention/test_gdn.cu
  LIBS ninfer_ops_linear_attention)

ninfer_add_ops_test(test_ops_linear_attention_kda linear_attention/test_kda.cu
  LIBS ninfer_ops_linear_attention)
