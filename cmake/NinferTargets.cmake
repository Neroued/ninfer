function(ninfer_cuda_library target)
  if(NINFER_GPU_BACKEND STREQUAL "CUDA")
    set_target_properties("${target}" PROPERTIES
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    target_compile_options("${target}" PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  endif()
endfunction()

function(ninfer_cuda_non_rdc_archive target)
  if(NINFER_GPU_BACKEND STREQUAL "CUDA")
    set_target_properties("${target}" PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      CUDA_SEPARABLE_COMPILATION OFF
      CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
    target_compile_options("${target}" PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  endif()
endfunction()
