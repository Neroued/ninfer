add_executable(ninfer_bench_linear
  ops/linear/main.cu)
target_link_libraries(ninfer_bench_linear PRIVATE
  ninfer_ops_linear
  ninfer_ops_weight_preparer
  ninfer_ops_test_support
  ninfer_device
  ninfer_cuda_internal
  CUDA::cublasLt)
ninfer_cuda_library(ninfer_bench_linear)
ninfer_apply_warnings(ninfer_bench_linear)

add_executable(ninfer_bench_base
  ops/base/main.cu)
target_link_libraries(ninfer_bench_base PRIVATE
  ninfer_ops_base
  ninfer_ops_linear
  ninfer_ops_test_support
  ninfer_device
  ninfer_cuda_internal)
ninfer_cuda_library(ninfer_bench_base)
ninfer_apply_warnings(ninfer_bench_base)

add_executable(ninfer_bench_attention
  ops/attention/main.cu)
target_link_libraries(ninfer_bench_attention PRIVATE
  ninfer_ops_attention
  ninfer_ops_base
  ninfer_ops_test_support
  ninfer_device
  ninfer_cuda_internal)
ninfer_cuda_library(ninfer_bench_attention)
ninfer_apply_warnings(ninfer_bench_attention)

add_executable(ninfer_bench_linear_attention
  ops/linear_attention/main.cu)
target_link_libraries(ninfer_bench_linear_attention PRIVATE
  ninfer_ops_linear_attention
  ninfer_ops_linear
  ninfer_ops_weight_preparer
  ninfer_ops_test_support
  ninfer_device
  ninfer_cuda_internal)
ninfer_cuda_library(ninfer_bench_linear_attention)
ninfer_apply_warnings(ninfer_bench_linear_attention)

add_executable(ninfer_bench_moe
  ops/moe/main.cu)
target_link_libraries(ninfer_bench_moe PRIVATE
  ninfer_ops_moe
  ninfer_ops_linear
  ninfer_ops_test_support
  ninfer_device
  ninfer_cuda_internal)
ninfer_cuda_library(ninfer_bench_moe)
ninfer_apply_warnings(ninfer_bench_moe)

add_executable(ninfer_bench_comm
  comm/ninfer_bench_comm.cpp)
target_link_libraries(ninfer_bench_comm PRIVATE
  ninfer_comm
  ninfer_ops_base
  ninfer_device
  ninfer_cuda_internal)
ninfer_apply_warnings(ninfer_bench_comm)

add_executable(ninfer_test_moe_dist
  comm/ninfer_test_moe_dist.cpp)
target_link_libraries(ninfer_test_moe_dist PRIVATE
  ninfer_comm
  ninfer_ops_moe
  ninfer_ops_base
  ninfer_device
  ninfer_cuda_internal)
ninfer_apply_warnings(ninfer_test_moe_dist)

add_executable(ninfer_test_l2_runtime_dist
  comm/ninfer_test_l2_runtime_dist.cpp)
target_link_libraries(ninfer_test_l2_runtime_dist PRIVATE
  ninfer_models_common
  ninfer_distributed
  ninfer_comm
  ninfer_device
  ninfer_cuda_internal)
ninfer_apply_warnings(ninfer_test_l2_runtime_dist)
