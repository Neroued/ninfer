if(TARGET ninfer_ops_linear)
  add_executable(ninfer_bench_linear
    ops/linear/main.cu
    ops/linear/pair_bench_sm12x.cu
    ops/linear/probe_sm12x.cu
    ops/linear/cublaslt_sm12x.cu)
  target_compile_definitions(ninfer_bench_linear PRIVATE NINFER_BENCH_PAIR=1)
  ninfer_apply_target_private_defines(ninfer_bench_linear)
  target_link_libraries(ninfer_bench_linear PRIVATE
    ninfer_ops_linear
    ninfer_ops_weight_preparer
    ninfer_ops_test_support
    ninfer_device
    ninfer_gpu_internal)
  target_link_libraries(ninfer_bench_linear PRIVATE CUDA::cublasLt ${CMAKE_DL_LIBS})
  ninfer_gpu_library(ninfer_bench_linear)
  ninfer_apply_warnings(ninfer_bench_linear)
endif()

if(TARGET ninfer_ops_base)
  add_executable(ninfer_bench_normalization_stem
    ops/base/bench_normalization_stem.cu)
  target_link_libraries(ninfer_bench_normalization_stem PRIVATE
    ninfer_ops_base
    ninfer_ops_test_support
    ninfer_device
    ninfer_gpu_internal)
  ninfer_gpu_library(ninfer_bench_normalization_stem)
  ninfer_apply_warnings(ninfer_bench_normalization_stem)
endif()

if(TARGET ninfer_ops_base AND TARGET ninfer_ops_linear)
  add_executable(ninfer_bench_base
    ops/base/main.cu)
  target_link_libraries(ninfer_bench_base PRIVATE
    ninfer_ops_base
    ninfer_ops_weight_preparer
    ninfer_ops_linear
    ninfer_ops_test_support
    ninfer_device
    ninfer_gpu_internal)
  ninfer_gpu_library(ninfer_bench_base)
  ninfer_apply_warnings(ninfer_bench_base)
endif()

if(TARGET ninfer_ops_attention AND TARGET ninfer_ops_base AND TARGET ninfer_ops_linear)
  add_executable(ninfer_bench_attention
    ops/attention/main.cu)
  target_link_libraries(ninfer_bench_attention PRIVATE
    ninfer_ops_attention
    ninfer_ops_base
    ninfer_ops_linear
    ninfer_ops_weight_preparer
    ninfer_ops_test_support
    ninfer_device
    ninfer_gpu_internal)
  ninfer_gpu_library(ninfer_bench_attention)
  ninfer_apply_warnings(ninfer_bench_attention)
endif()

if(TARGET ninfer_ops_linear_attention AND TARGET ninfer_ops_linear)
  add_executable(ninfer_bench_linear_attention
    ops/linear_attention/main.cu)
  target_link_libraries(ninfer_bench_linear_attention PRIVATE
    ninfer_ops_linear_attention
    ninfer_ops_linear
    ninfer_ops_weight_preparer
    ninfer_ops_test_support
    ninfer_device
    ninfer_gpu_internal)
  ninfer_gpu_library(ninfer_bench_linear_attention)
  ninfer_apply_warnings(ninfer_bench_linear_attention)
endif()

if(TARGET ninfer_ops_moe AND TARGET ninfer_ops_linear)
  add_executable(ninfer_bench_moe
    ops/moe/main.cu)
  target_link_libraries(ninfer_bench_moe PRIVATE
    ninfer_ops_moe
    ninfer_ops_linear
    ninfer_ops_weight_preparer
    ninfer_ops_test_support
    ninfer_device
    ninfer_gpu_internal)
  ninfer_gpu_library(ninfer_bench_moe)
  ninfer_apply_warnings(ninfer_bench_moe)
endif()

if(TARGET ninfer_ops_base)
  add_executable(ninfer_bench_comm
    comm/ninfer_bench_comm.cpp)
  target_link_libraries(ninfer_bench_comm PRIVATE
    ninfer_comm
    ninfer_ops_base
    ninfer_device
    ninfer_gpu_internal)
  ninfer_apply_warnings(ninfer_bench_comm)
endif()

if(TARGET ninfer_ops_moe AND TARGET ninfer_ops_base)
  add_executable(ninfer_test_moe_dist
    comm/ninfer_test_moe_dist.cpp)
  target_link_libraries(ninfer_test_moe_dist PRIVATE
    ninfer_comm
    ninfer_ops_moe
    ninfer_ops_base
    ninfer_device
    ninfer_gpu_internal)
  ninfer_apply_warnings(ninfer_test_moe_dist)
endif()

if(TARGET ninfer_models_common)
  add_executable(ninfer_test_l2_runtime_dist
    comm/ninfer_test_l2_runtime_dist.cpp)
  target_link_libraries(ninfer_test_l2_runtime_dist PRIVATE
    ninfer_models_common
    ninfer_distributed
    ninfer_comm
    ninfer_device
    ninfer_gpu_internal)
  ninfer_apply_warnings(ninfer_test_l2_runtime_dist)
endif()

if(TARGET ninfer_ops_residual)
  add_executable(ninfer_bench_residual
    ops/residual/main.cu)
  target_link_libraries(ninfer_bench_residual PRIVATE
    ninfer_ops_residual
    ninfer_ops_test_support
    ninfer_device
    ninfer_gpu_internal)
  ninfer_gpu_library(ninfer_bench_residual)
  ninfer_apply_warnings(ninfer_bench_residual)
endif()
