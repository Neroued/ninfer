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
