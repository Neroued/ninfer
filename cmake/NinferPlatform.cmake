# Discover available hardware target plugins from cmake/targets/*.cmake.
file(GLOB _ninfer_target_files CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/targets/*.cmake")
set(ninfer_valid_targets "")
foreach(_f IN LISTS _ninfer_target_files)
  get_filename_component(_stem "${_f}" NAME_WE)
  list(APPEND ninfer_valid_targets "${_stem}")
endforeach()
list(SORT ninfer_valid_targets)
set_property(CACHE NINFER_TARGET PROPERTY STRINGS ${ninfer_valid_targets})

set(_ninfer_target_file "${CMAKE_CURRENT_LIST_DIR}/targets/${NINFER_TARGET}.cmake")
if(NOT EXISTS "${_ninfer_target_file}")
  list(JOIN ninfer_valid_targets ", " ninfer_target_choices)
  message(FATAL_ERROR
    "Unknown NINFER_TARGET '${NINFER_TARGET}'. Discovered targets in cmake/targets/: ${ninfer_target_choices}")
endif()

if(DEFINED NINFER_CONFIGURED_TARGET AND
   NOT NINFER_CONFIGURED_TARGET STREQUAL NINFER_TARGET)
  message(FATAL_ERROR
    "This build directory belongs to '${NINFER_CONFIGURED_TARGET}'; "
    "use a separate build directory for '${NINFER_TARGET}'")
endif()

set(NINFER_HAS_GPU 0)
set(NINFER_GPU_BACKEND "NONE")
set(NINFER_GPU_ARCHITECTURE "")
set(NINFER_PROCESSOR_PATTERN "")
set(NINFER_TARGET_PRIVATE_MACRO "")
set(NINFER_HAS_PDL 0)
set(NINFER_HAS_MEMCPY_BATCH_ASYNC 0)
set(NINFER_HAS_GPU_VMM 0)
set(NINFER_COMM_ENABLE_NCCL_DEVICE_API 1)

include("${_ninfer_target_file}")

if(NINFER_HAS_GPU AND NOT NINFER_GPU_BACKEND STREQUAL "NONE")
  string(TOLOWER "${NINFER_GPU_BACKEND}" _ninfer_backend_lower)
  set(_ninfer_backend_file "${CMAKE_CURRENT_LIST_DIR}/backends/${_ninfer_backend_lower}.cmake")
  if(EXISTS "${_ninfer_backend_file}")
    include("${_ninfer_backend_file}")
  endif()
endif()

if(NINFER_HAS_GPU)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
     (NOT NINFER_PROCESSOR_PATTERN STREQUAL "" AND
      NOT CMAKE_SYSTEM_PROCESSOR MATCHES "${NINFER_PROCESSOR_PATTERN}"))
    message(FATAL_ERROR
      "Target '${NINFER_TARGET}' does not support ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}")
  endif()
  if(COMMAND ninfer_target_configure_toolchain)
    ninfer_target_configure_toolchain()
  else()
    message(FATAL_ERROR
      "GPU target '${NINFER_TARGET}' (backend '${NINFER_GPU_BACKEND}') must define ninfer_target_configure_toolchain()")
  endif()
endif()

set(NINFER_CONFIGURED_TARGET "${NINFER_TARGET}" CACHE INTERNAL "Configured NInfer target")

if(NINFER_HAS_GPU)
  message(STATUS "NInfer target: ${NINFER_TARGET} (${NINFER_GPU_BACKEND}, ${CMAKE_SYSTEM_PROCESSOR}, arch=${NINFER_GPU_ARCHITECTURE})")
else()
  message(STATUS "NInfer target: cpu-only (${CMAKE_SYSTEM_PROCESSOR})")
endif()

# Inject target-private compile definitions strictly PRIVATE on L1 hardware targets only.
function(ninfer_apply_target_private_defines target)
  if(NINFER_TARGET_PRIVATE_MACRO)
    target_compile_definitions("${target}" PRIVATE "${NINFER_TARGET_PRIVATE_MACRO}=1")
  endif()
  if(NINFER_HAS_GPU)
    target_compile_definitions("${target}" PRIVATE
      "NINFER_HAS_PDL=${NINFER_HAS_PDL}"
      "NINFER_HAS_MEMCPY_BATCH_ASYNC=${NINFER_HAS_MEMCPY_BATCH_ASYNC}"
      "NINFER_HAS_GPU_VMM=${NINFER_HAS_GPU_VMM}"
      "NINFER_COMM_ENABLE_NCCL_DEVICE_API=${NINFER_COMM_ENABLE_NCCL_DEVICE_API}")
  endif()
endfunction()
