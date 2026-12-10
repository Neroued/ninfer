# Register one modular L1 op domain library: ninfer_ops_<NAME>
# Compiles GPU kernels non-RDC for optimal register allocation without cross-TU RDC bloat.
function(ninfer_add_ops_domain)
  cmake_parse_arguments(PARSE_ARGV 0 OPS "" "NAME" "NON_RDC_SOURCES;HOST_SOURCES;EXTRA_PRIVATE_LIBS")
  if(NOT OPS_NAME)
    message(FATAL_ERROR "ninfer_add_ops_domain: NAME is required")
  endif()

  set(_domain_lib "ninfer_ops_${OPS_NAME}")

  if(OPS_HOST_SOURCES)
    set(_kernel_lib "")
    if(OPS_NON_RDC_SOURCES)
      set(_kernel_lib "${_domain_lib}_kernels")
      add_library(${_kernel_lib} STATIC ${OPS_NON_RDC_SOURCES})
      target_link_libraries(${_kernel_lib}
        PRIVATE ninfer_ops_common ninfer_device ninfer_cuda_internal CUDA::cuda_driver ${OPS_EXTRA_PRIVATE_LIBS})
      ninfer_cuda_non_rdc_archive(${_kernel_lib})
      ninfer_apply_target_private_defines(${_kernel_lib})
      ninfer_apply_warnings(${_kernel_lib})
    endif()

    add_library(${_domain_lib} STATIC ${OPS_HOST_SOURCES})
    target_link_libraries(${_domain_lib}
      PUBLIC ninfer_headers ninfer_device ninfer_artifact
      PRIVATE ninfer_ops_common ${_kernel_lib} ninfer_cuda_internal CUDA::cuda_driver ${OPS_EXTRA_PRIVATE_LIBS})
    ninfer_apply_target_private_defines(${_domain_lib})
    ninfer_apply_warnings(${_domain_lib})
  else()
    if(NOT OPS_NON_RDC_SOURCES)
      message(FATAL_ERROR "ninfer_add_ops_domain(${OPS_NAME}): at least one source is required")
    endif()
    add_library(${_domain_lib} STATIC ${OPS_NON_RDC_SOURCES})
    target_link_libraries(${_domain_lib}
      PUBLIC ninfer_headers ninfer_device ninfer_artifact
      PRIVATE ninfer_ops_common ninfer_cuda_internal CUDA::cuda_driver ${OPS_EXTRA_PRIVATE_LIBS})
    ninfer_cuda_non_rdc_archive(${_domain_lib})
    ninfer_apply_target_private_defines(${_domain_lib})
    ninfer_apply_warnings(${_domain_lib})
  endif()
endfunction()

# Finalize target assembly: build ninfer_ops_weight_preparer and the umbrella INTERFACE ninfer_ops.
function(ninfer_finalize_ops_target)
  cmake_parse_arguments(PARSE_ARGV 0 OPS "" "WEIGHT_PREPARER_SOURCE" "DOMAINS")
  if(NOT OPS_WEIGHT_PREPARER_SOURCE)
    message(FATAL_ERROR "ninfer_finalize_ops_target: WEIGHT_PREPARER_SOURCE is required")
  endif()

  add_library(ninfer_ops_weight_preparer STATIC ${OPS_WEIGHT_PREPARER_SOURCE})
  target_link_libraries(ninfer_ops_weight_preparer
    PUBLIC ninfer_headers ninfer_device ninfer_artifact
    PRIVATE ninfer_ops_common)
  ninfer_apply_target_private_defines(ninfer_ops_weight_preparer)
  ninfer_apply_warnings(ninfer_ops_weight_preparer)

  add_library(ninfer_ops INTERFACE)
  target_link_libraries(ninfer_ops
    INTERFACE ninfer_ops_weight_preparer ${OPS_DOMAINS})
endfunction()
