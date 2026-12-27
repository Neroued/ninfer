if(TARGET ninfer_bench_linear)
  target_sources(ninfer_bench_linear PRIVATE
    ops/linear/pair_bench_sm12x.cu
    ops/linear/probe_sm12x.cu
    ops/linear/cublaslt_sm12x.cu)
  target_compile_definitions(ninfer_bench_linear PRIVATE
    NINFER_BENCH_PAIR=1
    NINFER_BENCH_HAS_CUBLASLT=1)
  target_link_libraries(ninfer_bench_linear PRIVATE CUDA::cublasLt)
endif()
