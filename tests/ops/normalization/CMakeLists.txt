add_executable(test_ops_normalization ../../unit_cpu/main.cpp test_normalization.cu)
target_include_directories(test_ops_normalization PRIVATE "${PROJECT_SOURCE_DIR}/bench/ops/common")
target_link_libraries(test_ops_normalization PRIVATE
  ninfer_ops_base ninfer_ops_test_support ninfer_gpu_internal ninfer::doctest)
ninfer_gpu_library(test_ops_normalization)
ninfer_apply_warnings(test_ops_normalization)
add_test(NAME test_ops_normalization COMMAND test_ops_normalization)
set_tests_properties(test_ops_normalization PROPERTIES TIMEOUT 300)
