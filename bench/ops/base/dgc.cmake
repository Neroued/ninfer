# Configure with -DCMAKE_PROJECT_INCLUDE="$PWD/bench/ops/base/dgc.cmake"
# to add the cross-domain DFlash2 chains to ninfer_bench_base.
if(PROJECT_IS_TOP_LEVEL)
  function(ninfer_link_dgc_bench)
    target_link_libraries(ninfer_bench_base PRIVATE ninfer_ops_residual)
    target_compile_definitions(ninfer_bench_base PRIVATE NINFER_BENCH_DGC=1)
  endfunction()
  cmake_language(DEFER CALL ninfer_link_dgc_bench)
endif()
