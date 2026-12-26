# Initialize per-target hardware profile and capability metadata library: ninfer_ops_target_hw.
# Linked PRIVATE by ops domains and exported to ninfer_ops_test_support so L1 ops, tests, and
# benches can query physical chip roofline and supported formats without leaking src/ops headers
# or capability queries into L2-L5 compile closures.
function(ninfer_init_ops_target)
  cmake_parse_arguments(PARSE_ARGV 0 OPS "" "HW_PROFILE_SOURCE" "EXTRA_PRIVATE_LIBS")
  if(NOT OPS_HW_PROFILE_SOURCE)
    message(FATAL_ERROR "ninfer_init_ops_target: HW_PROFILE_SOURCE is required")
  endif()

  add_library(ninfer_ops_target_hw STATIC ${OPS_HW_PROFILE_SOURCE})
  target_link_libraries(ninfer_ops_target_hw
    PUBLIC ninfer_ops_common
    PRIVATE ${OPS_EXTRA_PRIVATE_LIBS})
  ninfer_apply_target_private_defines(ninfer_ops_target_hw)
  ninfer_apply_warnings(ninfer_ops_target_hw)
  if(TARGET ninfer_ops_test_support)
    target_link_libraries(ninfer_ops_test_support PUBLIC ninfer_ops_target_hw)
  endif()
endfunction()

# Register one modular L1 op domain library: ninfer_ops_<NAME>
# Compiles GPU kernels non-RDC for optimal register allocation without cross-TU RDC bloat.
function(ninfer_add_ops_domain)
  cmake_parse_arguments(PARSE_ARGV 0 OPS "" "NAME" "NON_RDC_SOURCES;HOST_SOURCES;EXTRA_PRIVATE_LIBS")
  if(NOT OPS_NAME)
    message(FATAL_ERROR "ninfer_add_ops_domain: NAME is required")
  endif()
  if(NOT TARGET ninfer_ops_target_hw)
    message(FATAL_ERROR "ninfer_add_ops_domain(${OPS_NAME}): call ninfer_init_ops_target() first")
  endif()

  set(_domain_lib "ninfer_ops_${OPS_NAME}")

  if(OPS_HOST_SOURCES)
    set(_kernel_lib "")
    if(OPS_NON_RDC_SOURCES)
      set(_kernel_lib "${_domain_lib}_kernels")
      add_library(${_kernel_lib} STATIC ${OPS_NON_RDC_SOURCES})
      target_link_libraries(${_kernel_lib}
        PRIVATE ninfer_ops_common ninfer_ops_target_hw ninfer_device ninfer_gpu_internal ninfer_gpu_driver ${OPS_EXTRA_PRIVATE_LIBS})
      ninfer_gpu_non_rdc_archive(${_kernel_lib})
      ninfer_apply_target_private_defines(${_kernel_lib})
      ninfer_apply_warnings(${_kernel_lib})
    endif()

    add_library(${_domain_lib} STATIC ${OPS_HOST_SOURCES})
    target_link_libraries(${_domain_lib}
      PUBLIC ninfer_headers ninfer_device ninfer_artifact
      PRIVATE ninfer_ops_common ninfer_ops_target_hw ${_kernel_lib} ninfer_gpu_internal ninfer_gpu_driver ${OPS_EXTRA_PRIVATE_LIBS})
    ninfer_apply_target_private_defines(${_domain_lib})
    ninfer_apply_warnings(${_domain_lib})
  else()
    if(NOT OPS_NON_RDC_SOURCES)
      message(FATAL_ERROR "ninfer_add_ops_domain(${OPS_NAME}): at least one source is required")
    endif()
    add_library(${_domain_lib} STATIC ${OPS_NON_RDC_SOURCES})
    target_link_libraries(${_domain_lib}
      PUBLIC ninfer_headers ninfer_device ninfer_artifact
      PRIVATE ninfer_ops_common ninfer_ops_target_hw ninfer_gpu_internal ninfer_gpu_driver ${OPS_EXTRA_PRIVATE_LIBS})
    ninfer_gpu_non_rdc_archive(${_domain_lib})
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
  set(_wp_has_gpu FALSE)
  foreach(_src IN LISTS OPS_WEIGHT_PREPARER_SOURCE)
    if(_src MATCHES "\\.cu$")
      set(_wp_has_gpu TRUE)
    endif()
  endforeach()
  if(_wp_has_gpu)
    target_link_libraries(ninfer_ops_weight_preparer
      PUBLIC ninfer_headers ninfer_device ninfer_artifact
      PRIVATE ninfer_ops_common ninfer_gpu_internal)
    ninfer_gpu_non_rdc_archive(ninfer_ops_weight_preparer)
  else()
    target_link_libraries(ninfer_ops_weight_preparer
      PUBLIC ninfer_headers ninfer_device ninfer_artifact
      PRIVATE ninfer_ops_common)
  endif()
  ninfer_apply_target_private_defines(ninfer_ops_weight_preparer)
  ninfer_apply_warnings(ninfer_ops_weight_preparer)

  add_library(ninfer_ops INTERFACE)
  target_link_libraries(ninfer_ops
    INTERFACE ninfer_ops_target_hw ninfer_ops_weight_preparer ${OPS_DOMAINS})
endfunction()
