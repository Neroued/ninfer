add_executable(test_ops_linear
  ../unit_cpu/main.cpp
  linear/test_linear.cu)
target_include_directories(test_ops_linear PRIVATE
  "${PROJECT_SOURCE_DIR}/src"
  "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(test_ops_linear PRIVATE
  ninfer_ops
  ninfer_ops_common
  ninfer_device
  ninfer::doctest)
ninfer_cuda_library(test_ops_linear)
ninfer_apply_warnings(test_ops_linear)
add_test(NAME test_ops_linear COMMAND test_ops_linear)
set_tests_properties(test_ops_linear PROPERTIES TIMEOUT 300)
