cmake_minimum_required(VERSION 3.25)
project(ninfer LANGUAGES C CXX)

set(NINFER_TARGET "cpu-only" CACHE STRING "Hardware target")
set(NINFER_VERSION "" CACHE STRING "Optional explicit build version override (defaults to git describe)")
option(NINFER_BUILD_TESTS "Enable testing" ON)
option(NINFER_BUILD_BENCH "Enable operator benchmarks" OFF)
option(NINFER_BUILD_ROUTER_ONLY "Build only pure-CPU ninfer-router without media dependencies" OFF)

include(cmake/NinferPlatform.cmake)
include(cmake/NinferCompiler.cmake)
include(cmake/NinferTargets.cmake)
include(cmake/Dependencies.cmake)

set(NINFER_VERSION_HEADER "${CMAKE_BINARY_DIR}/generated/ninfer_version_info.h")
execute_process(
  COMMAND "${CMAKE_COMMAND}"
    "-DSOURCE_DIR=${PROJECT_SOURCE_DIR}"
    "-DOUT_FILE=${NINFER_VERSION_HEADER}"
    "-DNINFER_TARGET=${NINFER_TARGET}"
    "-DNINFER_VERSION=${NINFER_VERSION}"
    -P "${PROJECT_SOURCE_DIR}/cmake/generate_version_header.cmake"
  RESULT_VARIABLE _ninfer_ver_rc)
if(NOT _ninfer_ver_rc EQUAL 0)
  message(FATAL_ERROR "Failed to generate ${NINFER_VERSION_HEADER}")
endif()
add_custom_target(ninfer_version_header
  COMMAND "${CMAKE_COMMAND}"
    "-DSOURCE_DIR=${PROJECT_SOURCE_DIR}"
    "-DOUT_FILE=${NINFER_VERSION_HEADER}"
    "-DNINFER_TARGET=${NINFER_TARGET}"
    "-DNINFER_VERSION=${NINFER_VERSION}"
    -P "${PROJECT_SOURCE_DIR}/cmake/generate_version_header.cmake"
  BYPRODUCTS "${NINFER_VERSION_HEADER}"
  COMMENT "Checking NInfer build version"
  VERBATIM)

add_library(ninfer_headers INTERFACE)
target_include_directories(ninfer_headers INTERFACE "${PROJECT_SOURCE_DIR}/include")

add_subdirectory(src)
add_subdirectory(apps)

if(NINFER_BUILD_TESTS AND NOT NINFER_BUILD_ROUTER_ONLY)
  enable_testing()
  add_subdirectory(tests)
endif()

if(NINFER_BUILD_BENCH AND NINFER_HAS_GPU AND NOT NINFER_BUILD_ROUTER_ONLY)
  add_subdirectory(bench)
endif()
