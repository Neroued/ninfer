cmake_minimum_required(VERSION 3.25)
project(ninfer LANGUAGES C CXX)

set(NINFER_TARGET "cpu-only" CACHE STRING "Hardware target")
option(NINFER_BUILD_TESTS "Enable testing" ON)
option(NINFER_BUILD_BENCH "Enable operator benchmarks" OFF)
option(NINFER_BUILD_ROUTER_ONLY "Build only pure-CPU ninfer-router without media dependencies" OFF)

include(cmake/NinferPlatform.cmake)
include(cmake/NinferCompiler.cmake)
include(cmake/NinferTargets.cmake)
include(cmake/Dependencies.cmake)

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
