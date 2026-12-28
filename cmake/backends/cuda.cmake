# Default NVIDIA CUDA backend hooks for cmake/targets/*.cmake plugins.
# Non-CUDA targets can supply cmake/backends/<backend>.cmake or define these same 4 hooks
# inside cmake/targets/<target>.cmake to plug into the build with zero edits to mainline CMake.

if(NOT COMMAND ninfer_target_configure_toolchain)
  macro(ninfer_target_configure_toolchain)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
      set(CMAKE_CUDA_ARCHITECTURES "${NINFER_GPU_ARCHITECTURE}"
        CACHE STRING "CUDA architectures to build" FORCE)
    endif()
    if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL NINFER_GPU_ARCHITECTURE)
      message(FATAL_ERROR
        "Target '${NINFER_TARGET}' requires CMAKE_CUDA_ARCHITECTURES='${NINFER_GPU_ARCHITECTURE}'; "
        "got '${CMAKE_CUDA_ARCHITECTURES}'")
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
  endmacro()
endif()

if(NOT COMMAND ninfer_target_configure_dependencies)
  macro(ninfer_target_configure_dependencies)
    find_package(CUDAToolkit REQUIRED)
    if(NOT TARGET ninfer_gpu_runtime)
      add_library(ninfer_gpu_runtime INTERFACE)
      target_link_libraries(ninfer_gpu_runtime INTERFACE CUDA::cudart)
    endif()
    if(NOT TARGET ninfer_gpu_driver)
      add_library(ninfer_gpu_driver INTERFACE)
      target_link_libraries(ninfer_gpu_driver INTERFACE CUDA::cuda_driver)
    endif()
    if(NOT DEFINED NINFER_HAS_MEMCPY_BATCH_ASYNC OR NINFER_HAS_MEMCPY_BATCH_ASYNC STREQUAL "AUTO")
      if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
        set(NINFER_HAS_MEMCPY_BATCH_ASYNC 1)
      else()
        set(NINFER_HAS_MEMCPY_BATCH_ASYNC 0)
      endif()
    endif()
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "10.2")
      set(NINFER_HAS_GPU_VMM 1)
    endif()
  endmacro()
endif()

if(NOT COMMAND ninfer_target_configure_gpu_library)
  function(ninfer_target_configure_gpu_library target mode)
    if(mode STREQUAL "NON_RDC")
      set_target_properties("${target}" PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
    else()
      set_target_properties("${target}" PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    target_compile_options("${target}" PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  endfunction()
endif()

if(NOT COMMAND ninfer_target_apply_gpu_warnings)
  function(ninfer_target_apply_gpu_warnings target)
    target_compile_options("${target}" PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>")
    if(NINFER_WARNINGS_AS_ERRORS)
      target_compile_options("${target}" PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>")
    endif()
  endfunction()
endif()
