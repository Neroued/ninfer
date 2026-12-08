add_executable(ninfer_bench_linear
  ops/linear/main.cu)
target_link_libraries(ninfer_bench_linear PRIVATE
  ninfer_ops
  ninfer_ops_common
  ninfer_device
  CUDA::cublasLt)
ninfer_cuda_library(ninfer_bench_linear)
ninfer_apply_warnings(ninfer_bench_linear)
