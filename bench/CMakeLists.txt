add_executable(ninfer_bench_linear
  ops/linear/main.cu)
target_link_libraries(ninfer_bench_linear PRIVATE
  ninfer_ops_linear
  ninfer_ops_weight_preparer
  ninfer_ops_test_support
  ninfer_device
  CUDA::cublasLt)
ninfer_cuda_library(ninfer_bench_linear)
ninfer_apply_warnings(ninfer_bench_linear)
