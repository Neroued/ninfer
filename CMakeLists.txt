cmake_minimum_required(VERSION 3.28)

# CMake 3.28+ enables C++20 module dependency scanning (CXX_SCAN/dyndep) by default.
# With MSVC that scanner loses classic dependency tracking: edits to .inl headers do
# not dirty the translation units that include them, and compile-definition changes
# do not dirty any, so incremental builds link stale or mixed-version objects into
# the static archives (observed as silently degraded binaries). The project uses no
# C++20 modules, so restore the reliable /showIncludes-based tracking on Windows.
if(WIN32)
  set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
endif()

include(cmake/NinferPlatform.cmake)

project(ninfer LANGUAGES C CXX CUDA)
ninfer_validate_platform()

# --- Global settings ---------------------------------------------------------
option(NINFER_BUILD_ENGINE "Build models, frontend and Engine" ON)
option(NINFER_BUILD_APPS "Build the NInfer CLI, server and perplexity evaluator" ON)
option(BUILD_TESTING "Build NInfer tests" OFF)
option(NINFER_BUILD_BENCHMARKS "Build NInfer benchmarks" OFF)
option(NINFER_ENABLE_DISTRIBUTED "Build distributed execution and NCCL communication" OFF)

if(NINFER_BUILD_APPS AND NOT NINFER_BUILD_ENGINE)
  message(FATAL_ERROR "NINFER_BUILD_APPS requires NINFER_BUILD_ENGINE")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)        # clangd / IDE tooling
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(WIN32)
  # windows.h defines min/max macros that corrupt std::min/std::max and the CUDA
  # headers; NOMINMAX is required for every translation unit on Windows.
  add_compile_definitions(NOMINMAX)
  # CCCL (bundled with CUDA 13) hard-requires the conforming MSVC preprocessor,
  # and spdlog/fmt requires UTF-8 source encoding.
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
  # The heavily templated engine and model translation units exceed the default
  # number of COFF object-file sections on MSVC (C1128).
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/bigobj>)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS ninfer_link=1)
  set(CMAKE_JOB_POOL_LINK ninfer_link)
endif()

# Tests also exercise product input, logging and protocol adapters.
set(NINFER_BUILD_PRODUCT_SUPPORT OFF)
if(NINFER_BUILD_ENGINE AND (NINFER_BUILD_APPS OR BUILD_TESTING))
  set(NINFER_BUILD_PRODUCT_SUPPORT ON)
endif()

include(cmake/Dependencies.cmake)
include(cmake/NinferTargets.cmake)

# Project binaries share the same libraries and CUDA runtime. These defaults are
# set after third-party targets so their build policies remain independent.
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_LINK_DEPENDS_NO_SHARED ON)

# --- Subdirectories ----------------------------------------------------------
add_subdirectory(src)
if(NINFER_BUILD_APPS)
  add_subdirectory(apps)
endif()
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()
if(NINFER_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
